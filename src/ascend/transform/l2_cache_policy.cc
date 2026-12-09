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

// dav-3510 facts. The legal values per route come from the CANN 9.3 c_api
// asc_load_l2_cache_mode and asc_store_l2_cache_mode definitions. The capacity
// is the upper end of the range measured on Ascend 950 DP (64 to 128 MiB).
// Using the upper bound is conservative: small streams whose warm-input
// behaviour is unknown do not get bypassed merely because they exceed an
// arbitrary fraction of the smaller possible capacity.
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

int64_t SaturatingAdd(int64_t a, int64_t b) {
  if (a < 0 || b < 0) {
    return -1;
  }
  if (a > std::numeric_limits<int64_t>::max() - b) {
    return std::numeric_limits<int64_t>::max();
  }
  return a + b;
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
  // NORMAL_FIRST_VICTIM. UB->GM defaults to asc_store_l2_cache_mode's
  // NOTALLOC_CLEAN(4); the equal numeric value on a load is NOTALLOC_KEEP.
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
    } else {
      const int64_t streaming_bytes = input.kernel_streaming_bytes < 0
                                          ? input.total_bytes
                                          : input.kernel_streaming_bytes;
      const int64_t pressure_bytes =
          SaturatingAdd(streaming_bytes, input.reused_working_set_bytes);
      if (streaming_bytes < 0 || pressure_bytes < profile.MinBypassBytes()) {
        decision.reason = "streaming load below the bypass threshold";
      } else {
        decision.mode = kL2LoadNotallocKeep;
        decision.reason =
            streaming_bytes >= profile.MinBypassBytes()
                ? "streaming load bypasses L2 because kernel footprint exceeds capacity"
                : "streaming load bypasses L2 to preserve reuse";
      }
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
    if (input.reuse_proven && input.is_load && input.total_bytes >= 0 &&
        input.reuse_pressure_bytes >= profile.MinBypassBytes()) {
      // NORMAL_LAST_VICTIM is the CANN load mode for retaining a line longer
      // than NORMAL_FIRST_VICTIM. The analysis must prove both a read-read
      // overlap and enough streaming traffic between those two reads.
      decision.mode = kL2NormalLastVictim;
      decision.reason = "proven local reuse is retained under streaming pressure";
    } else {
      decision.reason = "reuse possible";
    }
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
    if (std::find(legal.begin(), legal.end(), mode) == legal.end()) {
      // A stale or incomplete hardware profile must fail safe, not abort an
      // otherwise valid compilation or emit an unverified DMA operand.
      decision.mode = std::nullopt;
      decision.reason += "; selected mode is not legal on this DMA route";
    } else {
      const std::optional<int> path_default = profile.PathDefault(input.route);
      if (path_default.has_value() && path_default.value() == mode) {
        // Lowering would pick the same mode; record nothing.
        decision.mode = std::nullopt;
      }
    }
  }
  decision.reason += " [class=";
  decision.reason += L2AccessClassName(input.cls);
  decision.reason += ", total_bytes>=";
  decision.reason += DescribeBytes(input.total_bytes);
  decision.reason += ", kernel_streaming_bytes>=";
  decision.reason += DescribeBytes(input.kernel_streaming_bytes < 0
                                       ? input.total_bytes
                                       : input.kernel_streaming_bytes);
  decision.reason += ", reused_working_set_bytes>=";
  decision.reason += DescribeBytes(input.reused_working_set_bytes);
  decision.reason += ", mode=";
  decision.reason += DescribeMode(decision.mode);
  decision.reason += "]";
  return decision;
}

} // namespace ascend
} // namespace tl
} // namespace tvm
