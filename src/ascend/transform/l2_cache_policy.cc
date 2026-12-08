/*!
 * \file tl/ascend/transform/l2_cache_policy.cc
 * \brief Cache-mode decision for the AutoL2Cache pass.
 */

#include "ascend/transform/l2_cache_policy.h"

#include "support/check.h"

#include <algorithm>
#include <cstdint>

namespace tvm {
namespace tl {
namespace ascend {

namespace {

// dav-3510 facts. The legal values per route come from the c_api function
// documentation. The capacity is the upper end of the range measured on
// Ascend 950 DP (64 to 128 MiB); see the l2-cache-auto-tuning knowledge base
// for the data.
L2HwProfile MakeDav3510Profile() {
  L2HwProfile profile;
  profile.arch = "dav-3510";
  profile.l2_capacity_bytes = int64_t{128} << 20;
  profile.gm_to_ub_load_modes = {0, 1, 2, 4, 5, 6};
  profile.gm_to_l1_load_modes = {0, 1, 2, 4};
  profile.ub_to_gm_store_modes = {0, 1, 2, 4, 12};
  profile.l0c_to_gm_store_modes = {0, 1, 2, 4};
  return profile;
}

const L2HwProfile kDav3510 = MakeDav3510Profile();

/*! \brief Text of a byte count that may be unknown. */
std::string DescribeBytes(int64_t bytes) {
  return bytes < 0 ? "unknown" : std::to_string(bytes);
}

/*! \brief Text of a mode, or the path default it falls back to. */
std::string DescribeMode(const std::optional<int> &mode) {
  return mode.has_value() ? std::to_string(mode.value()) : "default";
}

} // namespace

const L2HwProfile *L2HwProfile::Get(const std::string &arch) {
  if (arch == kDav3510.arch) {
    return &kDav3510;
  }
  return nullptr;
}

const std::vector<int> &L2HwProfile::LegalModes(L2Route route) const {
  static const std::vector<int> kEmpty;
  switch (route) {
  case L2Route::kGMToUB:
    return gm_to_ub_load_modes;
  case L2Route::kGMToL1:
    return gm_to_l1_load_modes;
  case L2Route::kUBToGM:
    return ub_to_gm_store_modes;
  case L2Route::kL0CToGM:
    return l0c_to_gm_store_modes;
  case L2Route::kNone:
    break;
  }
  return kEmpty;
}

std::optional<int> L2HwProfile::PathDefault(L2Route route) const {
  // Mirrors AscendCopyNode::Lower: loads and the fixpipe store default to
  // NORMAL_FIRST_VICTIM, the UB->GM store to the store enum's
  // NOTALLOC_CLEAN.
  switch (route) {
  case L2Route::kGMToUB:
  case L2Route::kGMToL1:
  case L2Route::kL0CToGM:
    return 0;
  case L2Route::kUBToGM:
    return 4;
  case L2Route::kNone:
    return std::nullopt;
  }
  return std::nullopt;
}

const char *L2AccessClassName(L2AccessClass cls) {
  switch (cls) {
  case L2AccessClass::kExplicit:
    return "explicit";
  case L2AccessClass::kUnknown:
    return "unknown";
  case L2AccessClass::kStreaming:
    return "streaming";
  case L2AccessClass::kSharedAcrossBlocks:
    return "shared_across_blocks";
  case L2AccessClass::kReusePossible:
    return "reuse_possible";
  case L2AccessClass::kWriteOnce:
    return "write_once";
  case L2AccessClass::kWriteThenRead:
    return "write_then_read";
  }
  return "unknown";
}

L2Decision DecideL2CachePolicy(const L2PolicyInput &input,
                               const L2HwProfile &profile,
                               bool experimental) {
  L2Decision decision;
  switch (input.cls) {
  case L2AccessClass::kExplicit:
    decision.reason = "explicit l2_cache_ctrl";
    break;
  case L2AccessClass::kUnknown:
    decision.reason = "access pattern unknown";
    break;
  case L2AccessClass::kStreaming:
    if (!input.is_load) {
      decision.reason = "streaming store keeps the path default";
    } else if (input.total_bytes < 0) {
      decision.reason = "streaming load with unknown footprint";
    } else if (input.total_bytes < profile.MinBypassBytes()) {
      decision.reason = "streaming load below the bypass threshold";
    } else {
      decision.mode = kL2LoadNotallocKeep;
      decision.reason = "streaming load bypasses L2";
    }
    break;
  case L2AccessClass::kSharedAcrossBlocks:
    // Experimental: keep bytes several blocks read in L2 for longer. The rule
    // has no performance data yet.
    if (experimental && input.is_load) {
      decision.mode = kL2NormalLastVictim;
      decision.reason = "shared across blocks (experimental)";
    } else {
      decision.reason = "shared across blocks";
    }
    break;
  case L2AccessClass::kReusePossible:
    decision.reason = "reuse possible";
    break;
  case L2AccessClass::kWriteOnce:
    decision.reason = "write-once store keeps the path default";
    break;
  case L2AccessClass::kWriteThenRead:
    // Experimental: keep a store that is read back in L2. The rule has no
    // performance data yet.
    if (experimental && !input.is_load) {
      decision.mode = kL2NormalLastVictim;
      decision.reason = "write then read (experimental)";
    } else {
      decision.reason = "write then read";
    }
    break;
  }

  if (decision.mode.has_value()) {
    const int mode = decision.mode.value();
    const std::vector<int> &legal = profile.LegalModes(input.route);
    ICHECK(std::find(legal.begin(), legal.end(), mode) != legal.end())
        << "AutoL2Cache: mode " << mode << " is not legal on DMA route "
        << static_cast<int>(input.route);
    const std::optional<int> path_default = profile.PathDefault(input.route);
    if (path_default.has_value() && path_default.value() == mode) {
      // Lowering would pick the same mode; record nothing.
      decision.mode = std::nullopt;
    }
  }
  decision.reason += " [class=";
  decision.reason += L2AccessClassName(input.cls);
  decision.reason += ", total_bytes>=";
  decision.reason += DescribeBytes(input.total_bytes);
  decision.reason += ", mode=";
  decision.reason += DescribeMode(decision.mode);
  decision.reason += "]";
  return decision;
}

} // namespace ascend
} // namespace tl
} // namespace tvm
