/*!
 * \file tl/ascend/transform/l2_cache_policy.h
 * \brief Stage 3 of AutoL2Cache: which hardware cache mode, and why.
 *
 * The policy is a pure function of an access summary. It never inspects IR,
 * so the decision table can be unit tested and its thresholds calibrated
 * without building a kernel. Access-pattern analysis lives in
 * l2_cache_access_analysis.h and l2_cache_reuse_analysis.h.
 *
 * Version one optimizes GM loads only, and only with two hardware modes:
 * NORMAL_LAST_VICTIM (1) for a proven reuse under cache pressure, and
 * NOTALLOC_KEEP (4) for a proven one-pass stream. Every other verdict keeps
 * the path default.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_L2_CACHE_POLICY_H_
#define TVM_TL_ASCEND_TRANSFORM_L2_CACHE_POLICY_H_

#include "ascend/transform/l2_cache_access_analysis.h"
#include "ascend/transform/l2_cache_reuse_analysis.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace tvm {
namespace tl {
namespace ascend {

/*! \brief dav-3510 c_api asc_load_l2_cache_mode::NORMAL_LAST_VICTIM. */
constexpr int kL2LoadNormalLastVictim = 1;

/*! \brief dav-3510 c_api asc_load_l2_cache_mode::NOTALLOC_KEEP. */
constexpr int kL2LoadNotallocKeep = 4;

/*! \brief Who decided the mode of a site. */
enum class DecisionSource {
  kExplicit, /*!< the user wrote l2_cache_ctrl */
  kAuto,     /*!< this policy selected a mode */
  kDefault,  /*!< the path default is kept */
};

/*! \brief Why a site received its verdict. */
enum class DecisionReason {
  kExplicitHintPreserved,
  kReuseDetected,
  kProvenStreaming,
  kLikelyStreaming,
  kUnknownAccess,
  kUnknownReuse,
  kInsufficientEvidence,
  kCachePressureNotMet,
  kUnsupportedPath,
  kOperationNotEligible,
  kNoBenefit,
};

const char *DecisionSourceName(DecisionSource source);
const char *DecisionReasonName(DecisionReason reason);

/*!
 * \brief Per-architecture L2 facts the policy is allowed to rely on.
 *
 * The legal modes are those of the CANN c_api enums the AscendC backend casts
 * the mode operand to: asc_load_l2_cache_mode on the two load routes and
 * asc_store_l2_cache_mode on the two store routes. A store mode and a load
 * mode that share a number mean different things, so they are kept apart.
 */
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

  /*! \brief Modes the hardware accepts on \p path; empty for other paths. */
  const std::vector<int> &LegalModes(AccessPath path) const;

  /*! \brief Mode lowering uses for a copy on \p path without any cache
   *         annotation; unset when the path does not reach GM. */
  std::optional<int> PathDefault(AccessPath path) const;
};

/*! \brief Per-block cache pressure of one kernel. */
struct CachePressure {
  /*! \brief Lower bound on the GM load bytes one block transfers. */
  int64_t load_bytes_per_block = 0;
  /*! \brief Lower bound on the bytes a proven reuse keeps live in one block. */
  int64_t reused_working_set_bytes = 0;
};

/*!
 * \brief Bound the cache pressure of \p collection.
 *
 * Block identifiers are not an execution order, so nothing here is multiplied
 * by the number of blocks: the result is what one block does on its own. That
 * under-counts a multi-block launch, which keeps the policy conservative.
 */
CachePressure ComputeCachePressure(const AccessCollection &collection,
                                   const ReuseAnalysis &reuse);

/*! \brief Everything the policy may look at for one site. */
struct PolicyInput {
  AccessOperation operation = AccessOperation::kOther;
  AccessPath path = AccessPath::kUnknown;
  bool has_explicit_hint = false;
  int explicit_mode = 0;
  bool region_resolved = false;
  bool footprint_known = false;
  int64_t footprint_bytes = -1;
  ReuseResult reuse = ReuseResult::kUnknown;
  uint8_t reuse_scope = kNoScope;
  EvidenceLevel evidence = EvidenceLevel::kUnknown;
  bool has_unmodeled_alias = false;
  int64_t retention_interval_bytes = -1;
  CachePressure pressure;
  /*!
   * \brief Keep the pre-2026-12 pressure gate for a proven one-pass load.
   *
   * The policy injects NOTALLOC_KEEP for every proven kNoReuse load. Setting
   * this restores the earlier rule, which additionally required the per-block
   * cache pressure to reach the L2 capacity, so that an experiment can compare
   * both policies on one build.
   */
  bool require_pressure = false;
};

/*! \brief Policy verdict for one site. */
struct PolicyDecision {
  DecisionSource source = DecisionSource::kDefault;
  DecisionReason reason = DecisionReason::kUnknownReuse;
  /*! \brief Mode recorded in l2_cache_ctrl; unset keeps the path default. */
  std::optional<int> mode;
  /*! \brief Human-readable provenance of the verdict. */
  std::string detail;
};

/*!
 * \brief Choose the cache mode for one GM access site.
 * \param input Access summary of the site.
 * \param profile Hardware profile of the target.
 * \return The mode to record, with the source and reason for the verdict.
 */
PolicyDecision DecideL2CachePolicy(const PolicyInput &input,
                                   const L2HwProfile &profile);

} // namespace ascend
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_L2_CACHE_POLICY_H_
