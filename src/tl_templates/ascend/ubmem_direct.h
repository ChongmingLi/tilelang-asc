#pragma once

#include "dcache_bypass.h"

namespace tl_ubmem {

// uint32 progress counters are monotone. A uint64 epoch must match exactly.
template <typename T>
__aicore__ inline void wait_until_local(__gm__ const T *word, uint64_t target) {
  static_assert(sizeof(T) == 4 || sizeof(T) == 8);
  constexpr bool exact = sizeof(T) == 8;
  if (exact ? !target : target > UINT32_MAX)
    trap();
  const uint64_t start = asc_get_system_cycle();
  auto ptr = const_cast<__gm__ T *>(word);
  while (true) {
    auto value = ::tl::read_gm_bypass_dcache(ptr);
    if (exact ? value == target : value >= target)
      return;
    if (static_cast<uint64_t>(asc_get_system_cycle()) - start >= 60000000000ULL)
      trap();
  }
}

} // namespace tl_ubmem
