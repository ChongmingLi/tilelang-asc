/*!
 * \file tl/ascend/transform/auto_l2_cache_pass.cc
 * \brief Compiler-selected L2 cache mode for Ascend DMA copies.
 *
 * The pass runs on semantic tl.tileop.ascend_copy calls. It classifies every
 * GM access site and, for a site that carries no user l2_cache_ctrl, records
 * the policy verdict in that same l2_cache_ctrl annotation, which lowering
 * already reads. The feature therefore adds no rule to the shared lowering
 * code. By default, only proven one-pass loads and read-read reuse under an
 * intervening streaming-pressure interval change the generated code; every
 * other verdict is a report unless experimental mode is on.
 *
 * A compiler-selected mode is indistinguishable from a user hint in the IR,
 * except for the l2_cache_policy_reason annotation that verbose mode adds.
 *
 * The pass itself is not gated on tl.enable_auto_l2_cache: the Ascend pipeline
 * only inserts it when that option is set, and a direct caller wants it to run.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "ascend/op/builtin.h"
#include "ascend/op/copy.h"
#include "ascend/transform/l2_cache_access_analysis.h"
#include "ascend/transform/l2_cache_policy.h"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace tvm {
namespace tl {

using namespace tirx;

namespace ascend {

namespace {

/*! \brief Why a site received its mode; written only in verbose mode. */
constexpr const char *kPolicyReasonAnnotation = "l2_cache_policy_reason";

/*! \brief Decisions of the sites the pass rewrites, keyed by their call. */
using DecisionMap =
    std::unordered_map<Call, L2Decision, ObjectPtrHash, ObjectPtrEqual>;

/*! \brief Rewrite the annotated copies; everything else passes verbatim. */
class AutoL2CacheRewriter : public StmtExprMutator {
public:
  static PrimFunc Rewrite(PrimFunc func, const DecisionMap &decisions) {
    AutoL2CacheRewriter rewriter(decisions);
    func.CopyOnWrite()->body = rewriter(func->body);
    return func;
  }

private:
  explicit AutoL2CacheRewriter(const DecisionMap &decisions)
      : decisions_(decisions) {}

  PrimExpr VisitExpr_(const CallNode *op) final {
    auto it = decisions_.find(GetRef<Call>(op));
    if (it == decisions_.end()) {
      return StmtExprMutator::VisitExpr_(op);
    }
    const L2Decision &decision = it->second;
    Map<String, ObjectRef> annotations = op->annotations;
    if (decision.mode.has_value()) {
      annotations.Set(kL2CacheCtrlAnnotation,
                      IntImm(DataType::Int(32), decision.mode.value()));
    }
    if (!decision.reason.empty()) {
      annotations.Set(kPolicyReasonAnnotation, StringImm(decision.reason));
    }
    return Call(op->dtype, op->op, op->args, annotations, op->span);
  }

  const DecisionMap &decisions_;
};

/*! \brief The policy's own name of an Ascend DMA path. */
L2Route ToRoute(DMAPath path) {
  switch (path) {
  case DMAPath::kGMToUB:
    return L2Route::kGMToUB;
  case DMAPath::kGMToL1:
    return L2Route::kGMToL1;
  case DMAPath::kUBToGM:
    return L2Route::kUBToGM;
  case DMAPath::kL0CToGM:
    return L2Route::kL0CToGM;
  case DMAPath::kNone:
  case DMAPath::kL1ToL0A:
  case DMAPath::kL1ToL0B:
  case DMAPath::kL1ToL0ASF:
  case DMAPath::kL1ToL0BSF:
  case DMAPath::kL0CToUB:
  case DMAPath::kUBToL1:
    return L2Route::kNone;
  }
  return L2Route::kNone;
}

/*! \brief Run the policy on one summary described by plain integers, for
 *         tests and probe programs that have no IR to analyze. */
L2Decision DecideFromIntegers(int64_t route, bool is_load, int64_t cls,
                              int64_t total_bytes,
                              int64_t l2_capacity_bytes,
                              bool experimental) {
  ICHECK_GE(route, 0);
  ICHECK_LT(route, static_cast<int64_t>(L2Route::kL0CToGM) + 1)
      << "AutoL2Cache: unknown DMA route " << route;
  ICHECK_GE(cls, 0);
  ICHECK_LT(cls, static_cast<int64_t>(L2AccessClass::kWriteThenRead) + 1)
      << "AutoL2Cache: unknown access class " << cls;
  L2HwProfile profile = *L2HwProfile::Get("dav-3510");
  ICHECK(l2_capacity_bytes >= 0) << "AutoL2Cache: negative L2 capacity";
  profile.l2_capacity_bytes = l2_capacity_bytes;
  L2PolicyInput input;
  input.route = static_cast<L2Route>(route);
  input.is_load = is_load;
  input.cls = static_cast<L2AccessClass>(cls);
  input.total_bytes = total_bytes;
  return DecideL2CachePolicy(input, profile, experimental);
}

/*! \brief Mode the policy selects, or -1 when it records none. */
int64_t L2DecideCachePolicyMode(int64_t route, bool is_load, int64_t cls,
                                int64_t total_bytes,
                                int64_t l2_capacity_bytes,
                                bool experimental) {
  const L2Decision decision =
      DecideFromIntegers(route, is_load, cls, total_bytes,
                         l2_capacity_bytes, experimental);
  return decision.mode.has_value() ? decision.mode.value() : -1;
}

/*! \brief Reason the policy attaches to its verdict. */
std::string L2DecideCachePolicyReason(int64_t route, bool is_load,
                                      int64_t cls, int64_t total_bytes,
                                      int64_t l2_capacity_bytes,
                                      bool experimental) {
  return DecideFromIntegers(route, is_load, cls, total_bytes,
                            l2_capacity_bytes, experimental)
      .reason;
}

} // namespace

} // namespace ascend

using namespace tirx::transform;

/*!
 * \brief Select the L2 cache mode of every GM access site the policy can
 *        prove a verdict for.
 * \param arch NPU arch of the target, e.g. "dav-3510".
 *
 * An arch without a verified hardware profile leaves the function unchanged.
 * PassContext options:
 *   tl.l2_cache_size_bytes       overrides the profile's L2 capacity
 *   tl.auto_l2_cache_verbose     log every verdict and record its reason
 *   tl.auto_l2_cache_experimental  also apply the trial modes
 */
tvm::transform::Pass AutoL2Cache(const String &arch) {
  auto pass_func = [arch](PrimFunc func, const IRModule &,
                          const PassContext &ctx) -> PrimFunc {
    const ascend::L2HwProfile *base_profile =
        ascend::L2HwProfile::Get(std::string(arch));
    if (base_profile == nullptr) {
      return func;
    }
    ascend::L2HwProfile profile = *base_profile;
    const int64_t capacity =
        ctx->GetConfig<IntImm>(kL2CacheSizeBytes,
                               IntImm(DataType::Int(64),
                                      profile.l2_capacity_bytes))
            .value()
            ->value;
    if (capacity >= 0) {
      profile.l2_capacity_bytes = capacity;
    }
    const bool verbose =
        ctx->GetConfig<Bool>(kAutoL2CacheVerbose, Bool(false)).value();
    const bool experimental =
        ctx->GetConfig<Bool>(kAutoL2CacheExperimental, Bool(false))
            .value();

    const ascend::L2AccessAnalysis analysis =
        ascend::L2AccessAnalysis::Analyze(func);
    if (verbose) {
      LOG(INFO) << "[AutoL2Cache] kernel summary: streaming_bytes>="
                << analysis.kernel_streaming_bytes
                << ", reused_working_set_bytes>="
                << analysis.reused_working_set_bytes << ", proof_queries="
                << analysis.proof_queries << ", proof_budget_exhausted="
                << analysis.proof_budget_exhausted;
    }
    ascend::DecisionMap decisions;
    for (const ascend::GMAccessSite &site : analysis.sites) {
      // A mode this pass recorded reads as a user hint on a later run, so the
      // site is kExplicit and needs no decision. Keep the reason an earlier
      // verbose run wrote for it.
      const bool has_reason =
          site.call->annotations.Get(ascend::kPolicyReasonAnnotation)
              .has_value();
      if (site.cls == ascend::L2AccessClass::kExplicit &&
          (!verbose || has_reason)) {
        continue;
      }
      ascend::L2PolicyInput input;
      input.route = ascend::ToRoute(site.path);
      input.is_load = site.is_load;
      input.cls = site.cls;
      input.total_bytes = site.total_bytes;
      input.kernel_streaming_bytes = analysis.kernel_streaming_bytes;
      input.reused_working_set_bytes = analysis.reused_working_set_bytes;
      input.reuse_proven = site.reuse_proven;
      input.reuse_pressure_bytes = site.reuse_pressure_bytes;
      ascend::L2Decision decision =
          ascend::DecideL2CachePolicy(input, profile, experimental);
      if (!site.note.empty()) {
        decision.reason += " (" + site.note + ")";
      }
      if (verbose) {
        LOG(INFO) << "[AutoL2Cache] " << site.buffer->name << " "
                  << (site.is_load ? "load" : "store") << ": "
                  << decision.reason << " (bypass from "
                  << profile.MinBypassBytes() << " bytes)";
      } else {
        decision.reason.clear();
      }
      if (decision.mode.has_value() || !decision.reason.empty()) {
        decisions.emplace(site.call, decision);
      }
    }
    if (decisions.empty()) {
      return func;
    }
    return ascend::AutoL2CacheRewriter::Rewrite(func, decisions);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.AutoL2Cache", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.AutoL2Cache", AutoL2Cache);
  refl::GlobalDef().def("tl.transform.L2DecideCachePolicyMode",
                        ascend::L2DecideCachePolicyMode);
  refl::GlobalDef().def("tl.transform.L2DecideCachePolicyReason",
                        ascend::L2DecideCachePolicyReason);
}

} // namespace tl
} // namespace tvm
