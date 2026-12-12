/*!
 * \file tl/ascend/transform/l2_cache_policy.cc
 * \brief Cache-mode decision for the AutoL2Cache pass.
 */

#include "ascend/transform/l2_cache_policy.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace tvm {
namespace tl {
namespace ascend {

namespace {

// dav-3510 facts, verified against the CANN 9.3 c_api headers the AscendC
// backend casts the mode operand to (asc/include/c_api/defs/enum.h):
//
//   asc_load_l2_cache_mode  = {NORMAL_FIRST_VICTIM 0, NORMAL_LAST_VICTIM 1,
//                              NORMAL_PERSISTENT 2, NOTALLOC_KEEP 4,
//                              NOTALLOC_CLEAN 5, NOTALLOC_DROP 6}
//   asc_store_l2_cache_mode = {NORMAL_FIRST_VICTIM 0, NORMAL_LAST_VICTIM 1,
//                              NORMAL_PERSISTENT 2, NOTALLOC_CLEAN 4}
//
// The two load routes take the load enum, the two store routes the store enum;
// a number that is legal on one is not automatically legal on the other.
//
// The capacity is the upper end of the range measured on Ascend 950 DP (64 to
// 128 MiB). Using the upper bound is conservative: a small stream whose
// warm-input behaviour is unknown is not bypassed merely because it exceeds a
// fraction of the smaller possible capacity.
L2HwProfile MakeDav3510Profile() {
  L2HwProfile profile;
  profile.arch = "dav-3510";
  profile.l2_capacity_bytes = int64_t{128} << 20;
  profile.gm_to_ub_load_modes = {0, 1, 2, 4, 5, 6};
  profile.gm_to_l1_load_modes = {0, 1, 2, 4, 5, 6};
  profile.ub_to_gm_store_modes = {0, 1, 2, 4};
  profile.l0c_to_gm_store_modes = {0, 1, 2, 4};
  return profile;
}

const L2HwProfile kDav3510 = MakeDav3510Profile();

/*! \brief Text of a byte count that may be unknown. */
std::string DescribeBytes(int64_t bytes) {
  return bytes < 0 ? "unknown" : std::to_string(bytes);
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

/*! \brief Whether \p path is a GM load route this version may optimize. */
bool IsOptimizableLoadPath(AccessPath path) {
  return path == AccessPath::kGMToUB || path == AccessPath::kGMToL1;
}

} // namespace

const L2HwProfile *L2HwProfile::Get(const std::string &arch) {
  if (arch == kDav3510.arch) {
    return &kDav3510;
  }
  return nullptr;
}

const std::vector<int> &L2HwProfile::LegalModes(AccessPath path) const {
  static const std::vector<int> kEmpty;
  switch (path) {
  case AccessPath::kGMToUB:
    return gm_to_ub_load_modes;
  case AccessPath::kGMToL1:
    return gm_to_l1_load_modes;
  case AccessPath::kUBToGM:
    return ub_to_gm_store_modes;
  case AccessPath::kL0CToGM:
    return l0c_to_gm_store_modes;
  case AccessPath::kUnknown:
    break;
  }
  return kEmpty;
}

std::optional<int> L2HwProfile::PathDefault(AccessPath path) const {
  // Mirrors AscendCopyNode::Lower: loads and the fixpipe store default to
  // NORMAL_FIRST_VICTIM. UB->GM defaults to asc_store_l2_cache_mode's
  // NOTALLOC_CLEAN(4); the equal numeric value on a load is NOTALLOC_KEEP.
  switch (path) {
  case AccessPath::kGMToUB:
  case AccessPath::kGMToL1:
  case AccessPath::kL0CToGM:
    return 0;
  case AccessPath::kUBToGM:
    return 4;
  case AccessPath::kUnknown:
    return std::nullopt;
  }
  return std::nullopt;
}

const char *DecisionSourceName(DecisionSource source) {
  switch (source) {
  case DecisionSource::kExplicit:
    return "explicit";
  case DecisionSource::kAuto:
    return "auto";
  case DecisionSource::kDefault:
    return "default";
  }
  return "default";
}

const char *DecisionReasonName(DecisionReason reason) {
  switch (reason) {
  case DecisionReason::kExplicitHintPreserved:
    return "explicit_hint_preserved";
  case DecisionReason::kReuseDetected:
    return "reuse_detected";
  case DecisionReason::kProvenStreaming:
    return "proven_streaming";
  case DecisionReason::kLikelyStreaming:
    return "likely_streaming";
  case DecisionReason::kUnknownAccess:
    return "unknown_access";
  case DecisionReason::kUnknownReuse:
    return "unknown_reuse";
  case DecisionReason::kInsufficientEvidence:
    return "insufficient_evidence";
  case DecisionReason::kCachePressureNotMet:
    return "cache_pressure_not_met";
  case DecisionReason::kUnsupportedPath:
    return "unsupported_path";
  case DecisionReason::kOperationNotEligible:
    return "operation_not_eligible";
  case DecisionReason::kNoBenefit:
    return "no_benefit";
  }
  return "unknown_reuse";
}

CachePressure ComputeCachePressure(const AccessCollection &collection,
                                   const ReuseAnalysis &reuse) {
  CachePressure pressure;
  for (size_t i = 0; i < collection.sites.size(); ++i) {
    const AccessSite &site = collection.sites[i];
    if (site.operation != AccessOperation::kLoad) {
      continue;
    }
    if (site.bytes_per_block > 0) {
      pressure.load_bytes_per_block =
          SaturatingAdd(pressure.load_bytes_per_block, site.bytes_per_block);
    }
    const SiteReuse &site_reuse = reuse.sites[i];
    if (site_reuse.result == ReuseResult::kReuse &&
        site_reuse.evidence == EvidenceLevel::kProven &&
        site.bytes_per_exec > 0) {
      // One execution is a lower bound of the distinct bytes a reuse keeps
      // live in a block, whatever its iteration count is.
      pressure.reused_working_set_bytes = SaturatingAdd(
          pressure.reused_working_set_bytes, site.bytes_per_exec);
    }
  }
  if (pressure.load_bytes_per_block < 0) {
    pressure.load_bytes_per_block = -1;
  }
  if (pressure.reused_working_set_bytes < 0) {
    pressure.reused_working_set_bytes = -1;
  }
  return pressure;
}

PolicyDecision DecideL2CachePolicy(const PolicyInput &input,
                                   const L2HwProfile &profile) {
  PolicyDecision decision;

  // 1. A user hint is never overwritten, whatever the analysis says.
  if (input.has_explicit_hint) {
    decision.source = DecisionSource::kExplicit;
    decision.reason = DecisionReason::kExplicitHintPreserved;
    decision.detail = "the copy carries an explicit l2_cache_ctrl of " +
                      std::to_string(input.explicit_mode);
    return decision;
  }

  // 2. Only GM loads are optimized in this version.
  if (input.operation != AccessOperation::kLoad) {
    decision.reason = DecisionReason::kOperationNotEligible;
    decision.detail = std::string("only GM loads are optimized, this access is ") +
                      AccessOperationName(input.operation);
    return decision;
  }

  // 3. Only the two load routes carry a mode operand this version uses.
  if (!IsOptimizableLoadPath(input.path)) {
    decision.reason = DecisionReason::kUnsupportedPath;
    decision.detail = std::string("no automatic mode on DMA path ") +
                      AccessPathName(input.path);
    return decision;
  }

  // 4. An access whose region could not be resolved keeps its default.
  if (!input.region_resolved) {
    decision.reason = DecisionReason::kUnknownAccess;
    decision.detail = "the access region could not be resolved";
    return decision;
  }

  // 5. The reuse verdict decides between retention and bypass.
  if (input.reuse == ReuseResult::kReuse) {
    if (input.evidence != EvidenceLevel::kProven) {
      decision.reason = DecisionReason::kInsufficientEvidence;
      decision.detail = "reuse is likely but not proven";
      return decision;
    }
    if (input.retention_interval_bytes < 0) {
      decision.reason = DecisionReason::kNoBenefit;
      decision.detail =
          "proven reuse without a provable retention interval keeps the "
          "path default";
      return decision;
    }
    if (input.retention_interval_bytes < profile.l2_capacity_bytes) {
      decision.reason = DecisionReason::kCachePressureNotMet;
      decision.detail = "the reuse interval competes for " +
                        DescribeBytes(input.retention_interval_bytes) +
                        " bytes, below the L2 capacity of " +
                        DescribeBytes(profile.l2_capacity_bytes);
      return decision;
    }
    decision.mode = kL2LoadNormalLastVictim;
    decision.reason = DecisionReason::kReuseDetected;
    decision.detail = "proven reuse is retained under " +
                      DescribeBytes(input.retention_interval_bytes) +
                      " bytes of interval pressure";
  } else if (input.reuse == ReuseResult::kNoReuse) {
    // A proven one-pass load never reads a byte twice, so NOTALLOC_KEEP cannot
    // lose a reuse of its own data and only removes L2 pollution. The verdict
    // already encodes every condition the reuse analysis proved: no same-site
    // overlap, no cross-site overlap, no cross-block sharing, a resolved
    // region and no unmodelled alias. Nothing is re-checked here.
    if (input.require_pressure) {
      // Pre-2026-12 rule, kept only so an experiment can compare both policies
      // on one build: the per-block pressure had to reach the L2 capacity.
      const int64_t pressure =
          SaturatingAdd(input.pressure.load_bytes_per_block,
                        input.pressure.reused_working_set_bytes);
      if (pressure < 0 || pressure < profile.l2_capacity_bytes) {
        decision.reason = DecisionReason::kCachePressureNotMet;
        decision.detail = "one block moves " + DescribeBytes(pressure) +
                          " bytes, below the L2 capacity of " +
                          DescribeBytes(profile.l2_capacity_bytes);
        return decision;
      }
      decision.mode = kL2LoadNotallocKeep;
      decision.reason = DecisionReason::kProvenStreaming;
      decision.detail = "proven one-pass load bypasses L2 under " +
                        DescribeBytes(pressure) + " bytes of block pressure";
    } else {
      decision.mode = kL2LoadNotallocKeep;
      decision.reason = DecisionReason::kProvenStreaming;
      decision.detail = "proven one-pass load bypasses L2 unconditionally";
    }
  } else {
    decision.reason = input.evidence == EvidenceLevel::kLikely
                          ? DecisionReason::kLikelyStreaming
                          : DecisionReason::kUnknownReuse;
    decision.detail =
        input.evidence == EvidenceLevel::kLikely
            ? "structural streaming evidence without a proof"
            : "reuse could be neither proven nor refuted";
    return decision;
  }

  // 6. A stale or incomplete hardware profile must fail safe, not abort an
  // otherwise valid compilation or emit an unverified DMA operand.
  const std::vector<int> &legal = profile.LegalModes(input.path);
  if (std::find(legal.begin(), legal.end(), decision.mode.value()) ==
      legal.end()) {
    decision.mode = std::nullopt;
    decision.source = DecisionSource::kDefault;
    decision.reason = DecisionReason::kUnsupportedPath;
    decision.detail += "; the selected mode is not legal on this DMA path";
    return decision;
  }

  // 7. Lowering would pick the same mode; record nothing.
  const std::optional<int> path_default = profile.PathDefault(input.path);
  if (path_default.has_value() && path_default.value() == decision.mode) {
    decision.mode = std::nullopt;
    decision.source = DecisionSource::kDefault;
    decision.reason = DecisionReason::kNoBenefit;
    decision.detail += "; the mode equals the path default";
    return decision;
  }

  decision.source = DecisionSource::kAuto;
  return decision;
}

} // namespace ascend
} // namespace tl
} // namespace tvm
