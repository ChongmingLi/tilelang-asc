/*!
 * \file tl/ascend/transform/l2_cache_policy.h
 * \brief Hardware profile and cache-mode decision for the AutoL2Cache pass.
 *
 * The policy is a pure function of an access summary and never inspects IR.
 * Access-pattern analysis lives in l2_cache_access_analysis.h.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_L2_CACHE_POLICY_H_
#define TVM_TL_ASCEND_TRANSFORM_L2_CACHE_POLICY_H_

#include "ascend/op/oob_padding.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tvm {
namespace tl {
namespace ascend {

// dav-3510 c_api values that the policy may emit. They are the instruction
// operands: codegen casts the integer straight to asc_load_l2_cache_mode or
// asc_store_l2_cache_mode, whose numeric meaning differs for 4.
constexpr int kL2LoadNotallocKeep = 4;
constexpr int kL2LoadNormalLastVictim = 1;
constexpr int kL2StoreNormalLastVictim = 1;

/*! \brief How the kernel uses the bytes of one GM access site. */
enum class L2AccessClass {
  kExplicit,           /*!< carries a user l2_cache_ctrl; never rewritten */
  kUnknown,            /*!< index, footprint or reuse cannot be analyzed */
  kStreaming,          /*!< each byte is transferred exactly once per launch */
  kSharedAcrossBlocks, /*!< two blocks may transfer the same bytes */
  kReusePossible,      /*!< one block may transfer the same bytes twice */
  kWriteOnce,          /*!< store; nothing else touches the storage */
  kWriteThenRead,      /*!< store; another site touches the same storage */
};

/*! \brief Access summary handed to the policy. */
struct L2PolicyInput {
  DMAPath path = DMAPath::kNone;
  bool is_load = false;
  L2AccessClass cls = L2AccessClass::kUnknown;
  // Lower bound on the bytes every block transfers for this site in one
  // launch, or -1 when no positive lower bound is known.
  int64_t total_bytes = -1;
};

/*! \brief Policy verdict for one site. */
struct L2Decision {
  // Mode recorded in l2_cache_ctrl_auto; nullopt keeps the path default.
  Optional<Integer> mode;
  std::string reason;
};

/*! \brief Per-architecture L2 facts the policy is allowed to rely on. */
struct L2HwProfile {
  const char *arch = nullptr;
  int64_t l2_capacity_bytes = 0;
  // A streaming footprint below this may still be resident from an earlier
  // kernel's store, so it keeps the normal allocating mode.
  int64_t min_bypass_bytes = 0;
  std::vector<int> gm_to_ub_load_modes;
  std::vector<int> gm_to_l1_load_modes;
  std::vector<int> ub_to_gm_store_modes;
  std::vector<int> l0c_to_gm_store_modes;

  /*!
   * \brief Look up the profile of \p arch.
   * \return The profile, or nullptr when the arch has no verified facts.
   */
  static const L2HwProfile *Get(const std::string &arch);

  /*! \brief Modes the hardware accepts on \p path; empty for non-GM paths. */
  const std::vector<int> &LegalModes(DMAPath path) const;
};

/*!
 * \brief Mode lowering uses for a copy without any cache annotation.
 * \return The default, or nullopt when \p path does not reach GM.
 */
Optional<Integer> L2PathDefault(DMAPath path);

/*!
 * \brief Choose the cache mode for one GM access site.
 * \param input Access summary of the site.
 * \param profile Hardware profile of the target.
 * \param experimental Also apply the trial modes of the report-only classes.
 * \return The mode to record, with the reason for the verdict.
 */
L2Decision DecideL2CachePolicy(const L2PolicyInput &input,
                               const L2HwProfile &profile, bool experimental);

} // namespace ascend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_L2_CACHE_POLICY_H_
