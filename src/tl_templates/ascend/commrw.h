#pragma once

#include "dcache_bypass.h"

namespace tl_commrw {

// The launch context validates the registered signal slot and its bounds.
template <typename Region, typename Context>
__aicore__ inline void wait_flag(Region slot, uint64_t epoch,
                                 const Context &ctx) {
  if (!epoch)
    trap();
  auto flag = ctx.SignalPtr(slot);
  auto start = asc_get_system_cycle();
  while (::tl::read_gm_bypass_dcache(flag) != epoch) {
    if (asc_get_system_cycle() - start >= 1000000000LL)
      trap();
  }
}

} // namespace tl_commrw
