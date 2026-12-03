/*!
 * \file tl/ascend/transform/auto_l2_cache_pass.cc
 * \brief Compiler-selected L2 cache mode for Ascend DMA copies.
 *
 * The pass classifies every GM access site and records the policy verdict in
 * the l2_cache_ctrl_auto annotation, which AscendCopyNode::Lower reads only
 * when the copy carries no user l2_cache_ctrl. Only a proven one-pass load
 * changes the generated code; every other verdict is a report.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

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

// PassContext keys; mirror tilelang.transform.pass_config.PassConfigKey.
// Visible to AutoL2Cache() below, which lives outside this namespace.
constexpr const char *kEnableAutoL2Cache = "tl.enable_auto_l2_cache";
constexpr const char *kAutoL2CacheVerbose = "tl.auto_l2_cache_verbose";
constexpr const char *kAutoL2CacheExperimental =
    "tl.auto_l2_cache_experimental";
constexpr const char *kL2CacheSizeBytes = "tl.l2_cache_size_bytes";

namespace {

/*! \brief Why a site received its mode; written only in verbose mode. */
constexpr const char *kPolicyReasonAnnotation = "l2_cache_policy_reason";

/*! \brief Rewrite the annotated copies; everything else passes verbatim. */
class AutoL2CacheRewriter : public StmtExprMutator {
public:
  static PrimFunc
  Rewrite(PrimFunc func,
          const std::unordered_map<const CallNode *, L2Decision> &decisions) {
    AutoL2CacheRewriter rewriter(decisions);
    func.CopyOnWrite()->body = rewriter(func->body);
    return func;
  }

private:
  explicit AutoL2CacheRewriter(
      const std::unordered_map<const CallNode *, L2Decision> &decisions)
      : decisions_(decisions) {}

  PrimExpr VisitExpr_(const CallNode *op) override {
    auto it = decisions_.find(op);
    if (it == decisions_.end()) {
      return StmtExprMutator::VisitExpr_(op);
    }
    Map<String, ObjectRef> annotations = op->annotations;
    const L2Decision &decision = it->second;
    if (decision.mode.defined()) {
      annotations.Set(kL2CacheCtrlAutoAnnotation,
                      IntImm(DataType::Int(32), decision.mode.value()->value));
    }
    if (!decision.reason.empty()) {
      annotations.Set(kPolicyReasonAnnotation, StringImm(decision.reason));
    }
    return Call(op->dtype, op->op, op->args, annotations, op->span);
  }

  const std::unordered_map<const CallNode *, L2Decision> &decisions_;
};

} // namespace

} // namespace ascend

using namespace tirx::transform;

/*!
 * \brief Select the L2 cache mode of every GM access site the policy can
 *        prove a verdict for.
 * \param arch NPU arch of the target, e.g. "dav-3510".
 *
 * Disabled unless PassContext sets tl.enable_auto_l2_cache. An arch without
 * a verified hardware profile leaves the function unchanged.
 */
tvm::transform::Pass AutoL2Cache(const String &arch) {
  auto pass_func = [arch](PrimFunc func, const IRModule &,
                          const PassContext &ctx) -> PrimFunc {
    const bool enabled =
        ctx->GetConfig<Bool>(ascend::kEnableAutoL2Cache, Bool(false)).value();
    if (!enabled) {
      return func;
    }
    const ascend::L2HwProfile *base_profile =
        ascend::L2HwProfile::Get(std::string(arch));
    if (base_profile == nullptr) {
      return func;
    }
    ascend::L2HwProfile profile = *base_profile;
    const int64_t capacity =
        ctx->GetConfig<IntImm>(
               ascend::kL2CacheSizeBytes,
               IntImm(DataType::Int(64), profile.l2_capacity_bytes))
            .value()
            ->value;
    if (capacity > 0) {
      profile.l2_capacity_bytes = capacity;
      profile.min_bypass_bytes = capacity / 4;
    }
    const bool verbose =
        ctx->GetConfig<Bool>(ascend::kAutoL2CacheVerbose, Bool(false)).value();
    const bool experimental =
        ctx->GetConfig<Bool>(ascend::kAutoL2CacheExperimental, Bool(false))
            .value();

    ascend::L2AccessAnalysis analysis = ascend::L2AccessAnalysis::Analyze(func);
    std::unordered_map<const CallNode *, ascend::L2Decision> decisions;
    for (const ascend::GMAccessSite &site : analysis.sites) {
      const auto recorded =
          site.call->annotations.Get(kL2CacheCtrlAutoAnnotation);
      if (recorded.has_value()) {
        continue;
      }
      ascend::L2PolicyInput input;
      input.path = site.path;
      input.is_load = site.is_load;
      input.cls = site.cls;
      input.total_bytes = site.total_bytes;
      ascend::L2Decision decision =
          ascend::DecideL2CachePolicy(input, profile, experimental);
      if (!site.note.empty()) {
        decision.reason += " (" + site.note + ")";
      }
      if (verbose) {
        LOG(INFO) << "[AutoL2Cache] " << site.buffer->name << " "
                  << (site.is_load ? "load" : "store") << ": "
                  << decision.reason << " (bypass from "
                  << profile.min_bypass_bytes
                  << " bytes; footprint >= " << site.total_bytes << ")";
      } else {
        decision.reason.clear();
      }
      if (decision.mode.defined() || verbose) {
        decisions[site.call.get()] = decision;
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
}

} // namespace tl
} // namespace tvm
