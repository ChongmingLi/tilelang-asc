/*!
 * \file tl/ascend/transform/l2_cache_policy.h
 * \brief Hardware profile and cache-mode decision for the AutoL2Cache pass.
 *
 * The policy is a pure function of an access summary. It never inspects IR:
 * this header includes nothing but the standard library, so the decision table
 * can be unit tested, and its thresholds calibrated by probe programs,
 * without building a kernel. Access-pattern analysis lives in
 * l2_cache_access_analysis.h.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_L2_CACHE_POLICY_H_
#define TVM_TL_ASCEND_TRANSFORM_L2_CACHE_POLICY_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace tvm {
namespace tl {
namespace ascend {

/*! \brief dav-3510 c_api load mode that transfers without allocating an L2
 *         line. l2_cache_ctrl stores integers: the same number means
 *         something else for a store, so names exist only in this layer. */
constexpr int kL2LoadNotallocKeep = 4;

/*! \brief dav-3510 c_api NORMAL_LAST_VICTIM, legal on every DMA path. */
constexpr int kL2NormalLastVictim = 1;

/*! \brief How one DMA copy uses the bytes of a GM access site. */
enum class L2AccessClass {
  kExplicit,           /*!< carries a user l2_cache_ctrl; never rewritten */
  kUnknown,            /*!< index, footprint or reuse cannot be analyzed */
  kStreaming,          /*!< each byte is transferred exactly once per launch */
  kSharedAcrossBlocks, /*!< two blocks may transfer the same bytes */
  kReusePossible,      /*!< one block may transfer the same bytes twice */
  kWriteOnce,          /*!< store; nothing else touches the storage */
  kWriteThenRead,      /*!< store; another access touches the storage */
};

/*! \brief DMA routes that cross GM. Only these have an L2 cache operand. */
enum class L2Route {
  kNone,
  kGMToUB,
  kGMToL1,
  kUBToGM,
  kL0CToGM,
};

/*! \brief Access summary handed to the policy. */
struct L2PolicyInput {
  L2Route route = L2Route::kNone;
  bool is_load = false;
  L2AccessClass cls = L2AccessClass::kUnknown;
  // Lower bound on the bytes this site transfers in the whole launch, or -1
  // when no positive lower bound is known.
  int64_t total_bytes = -1;
  // Lower bound on unique bytes of all proven streaming loads in the launch.
  // -1 selects the single-site value for standalone policy queries.
  int64_t kernel_streaming_bytes = -1;
  // Conservative lower bound on the concurrently reused working set. Unknown
  // reuse contributes zero rather than making the policy more aggressive.
  int64_t reused_working_set_bytes = 0;
  // True only when analysis proves an actual read-read overlap, rather than
  // failing to prove disjointness.
  bool reuse_proven = false;
  // Lower bound on the reused bytes plus streaming bytes ordered between two
  // overlapping reads. -1 when no such interval is proven.
  int64_t reuse_pressure_bytes = -1;
};

/*! \brief Policy verdict for one site. */
struct L2Decision {
  // Mode recorded in l2_cache_ctrl; unset keeps the path default.
  std::optional<int> mode;
  // Why the site received its mode, with the class, footprint and mode.
  std::string reason;
};

/*! \brief Per-architecture L2 facts the policy is allowed to rely on. */
struct L2HwProfile {
  const char *arch = nullptr;
  int64_t l2_capacity_bytes = 0;
  std::vector<int> gm_to_ub_load_modes;
  std::vector<int> gm_to_l1_load_modes;
  std::vector<int> ub_to_gm_store_modes;
  std::vector<int> l0c_to_gm_store_modes;

  /*!
   * \brief Look up the profile of \p arch.
   * \return The profile, or nullptr when the arch has no verified facts.
   */
  static const L2HwProfile *Get(const std::string &arch);

  /*! \brief Modes the hardware accepts on \p route; empty for other routes. */
  const std::vector<int> &LegalModes(L2Route route) const;

  /*! \brief Mode lowering uses for a copy on \p route without any cache
   *         annotation; unset when the route does not reach GM. */
  std::optional<int> PathDefault(L2Route route) const;

  /*!
   * \brief Streaming footprint that cannot be wholly resident in L2.
   *
   * The policy also accounts for a proven reused working set. It deliberately
   * does not bypass a small isolated stream at an arbitrary capacity fraction:
   * NOTALLOC_KEEP discards warm-input reuse that the IR cannot disprove.
   */
  int64_t MinBypassBytes() const { return l2_capacity_bytes; }
};

/*! \brief Name of \p cls, used in reports. */
const char *L2AccessClassName(L2AccessClass cls);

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
