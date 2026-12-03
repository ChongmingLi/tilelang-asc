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

// Measured on Ascend 950 DP (dav-3510) in
// examples/ascend/README_l2_cache_full_chain.md: the effective L2 capacity
// lies between 64 and 128 MiB, and a one-pass stream runs 1.7-3% faster with
// notalloc_* than with normal_*, while a reused working set below the
// capacity runs 1.65x faster with normal_*.
L2HwProfile MakeDav3510Profile() {
  L2HwProfile profile;
  profile.arch = "dav-3510";
  profile.l2_capacity_bytes = int64_t{128} << 20;
  profile.min_bypass_bytes = profile.l2_capacity_bytes / 4;
  // Legal values per path, from the dav-3510 c_api function documentation.
  profile.gm_to_ub_load_modes = {0, 1, 2, 4, 5, 6};
  profile.gm_to_l1_load_modes = {0, 1, 2, 4};
  profile.ub_to_gm_store_modes = {0, 1, 2, 4, 12};
  profile.l0c_to_gm_store_modes = {0, 1, 2, 4};
  return profile;
}

const L2HwProfile kDav3510 = MakeDav3510Profile();

} // namespace

const L2HwProfile *L2HwProfile::Get(const std::string &arch) {
  if (arch == kDav3510.arch) {
    return &kDav3510;
  }
  return nullptr;
}

const std::vector<int> &L2HwProfile::LegalModes(DMAPath path) const {
  static const std::vector<int> kEmpty;
  switch (path) {
  case DMAPath::kGMToUB:
    return gm_to_ub_load_modes;
  case DMAPath::kGMToL1:
    return gm_to_l1_load_modes;
  case DMAPath::kUBToGM:
    return ub_to_gm_store_modes;
  case DMAPath::kL0CToGM:
    return l0c_to_gm_store_modes;
  default:
    return kEmpty;
  }
}

Optional<Integer> L2PathDefault(DMAPath path) {
  // Mirrors AscendCopyNode::Lower: loads and the fixpipe store default to
  // NORMAL_FIRST_VICTIM, the UB->GM store to the store enum's NOTALLOC_CLEAN.
  switch (path) {
  case DMAPath::kGMToUB:
  case DMAPath::kGMToL1:
  case DMAPath::kL0CToGM:
    return Integer(0);
  case DMAPath::kUBToGM:
    return Integer(4);
  default:
    return std::nullopt;
  }
}

L2Decision DecideL2CachePolicy(const L2PolicyInput &input,
                               const L2HwProfile &profile, bool experimental) {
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
    } else if (input.total_bytes < profile.min_bypass_bytes) {
      decision.reason = "streaming load below the bypass threshold";
    } else {
      decision.mode = Integer(kL2LoadNotallocKeep);
      decision.reason = "streaming load bypasses L2";
    }
    break;
  case L2AccessClass::kSharedAcrossBlocks:
    if (experimental && input.is_load) {
      decision.mode = Integer(kL2LoadNormalLastVictim);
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
    if (experimental && !input.is_load) {
      decision.mode = Integer(kL2StoreNormalLastVictim);
      decision.reason = "write then read (experimental)";
    } else {
      decision.reason = "write then read";
    }
    break;
  }

  if (decision.mode.defined()) {
    const int mode = static_cast<int>(decision.mode.value()->value);
    const std::vector<int> &legal = profile.LegalModes(input.path);
    ICHECK(std::find(legal.begin(), legal.end(), mode) != legal.end())
        << "AutoL2Cache: mode " << mode << " is not legal on DMA path "
        << static_cast<int>(input.path);
    Optional<Integer> path_default = L2PathDefault(input.path);
    if (path_default.defined() && path_default.value()->value == mode) {
      // Lowering would pick the same mode; record nothing.
      decision.mode = std::nullopt;
    }
  }
  return decision;
}

} // namespace ascend
} // namespace tl
} // namespace tvm
