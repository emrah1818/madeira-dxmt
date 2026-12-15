#pragma once

#include <cstdint>

namespace dxmt {

// Pure arithmetic behind GetAvailableTextureMem, split out so the host tier can
// pin the megabyte-granularity mask and the never-negative contract without a
// Metal device. The device supplies the two inputs it alone can read (the raw
// recommendedMaxWorkingSetSize budget and hasUnifiedMemory), the once-resolved
// DXMT_MAX_VRAM_MB ceiling, the running DEFAULT-pool allocation total, and
// halve_unified (true when the once-read MADEIRA_D9_TEXMEM_FULL is "0"); this applies the
// fixed transform:
//   - ml-er7: report the budget whole, as dxgi_adapter.cpp does since ml1042
//     (the unix side already returns this process's real video budget, so
//     halving it again starved D3D9 games of half of it). halve_unified = true
//     restores the old "halve on unified memory" and drops the floor below;
//   - clamp below 4 GB (0xfff00000) so the value fits UINT and the running
//     counter stays visible instead of saturating a multi-GB working set;
//   - apply the configurable ceiling (0 = none);
//   - subtract what the app has allocated, clamped at 0 (DXVK's max(mem, 0);
//     wined3d underflows here, a bug we do not port);
//   - ml-er7 floor: while the app is still under the ceiling, never report less
//     than kTexMemFloor (64 MB), so an engine polling this does not read "no
//     memory" (0 or a few MB) before it has used the budget. The floor is never
//     above the ceiling nor above raw_budget - used, and at or past the
//     ceiling the result is still 0, so the ceiling (the 32-bit address-space
//     guard in the device) is never lifted; the most it can overstate the
//     room left under the ceiling is 64 MB;
//   - mask to megabyte granularity (DXVK's & 0xfff00000, "as per spec").
// The mask guarantees (result & 0xFFFFF) == 0, and result is always >= 0.
constexpr uint64_t kTexMemFloor = 64ull << 20; // ml-er7

inline uint32_t
available_texture_mem_bytes(uint64_t raw_budget, bool unified, uint64_t config_cap_bytes, int64_t used,
                            bool halve_unified) {
  uint64_t bytes = raw_budget;
  if (unified && halve_unified) // ml-er7: old behaviour only (MADEIRA_D9_TEXMEM_FULL=0)
    bytes /= 2;

  constexpr uint64_t kReportCap = 0xfff00000ull;
  if (bytes > kReportCap)
    bytes = kReportCap;

  if (config_cap_bytes && bytes > config_cap_bytes)
    bytes = config_cap_bytes;

  if (used > 0) {
    uint64_t u = static_cast<uint64_t>(used);
    if (u >= bytes) {
      bytes = 0;
    } else if (halve_unified) {
      bytes -= u;
    } else {
      // ml-er7 floor. bytes <= raw_budget here, so raw_budget - u > 0.
      uint64_t floor = kTexMemFloor < bytes ? kTexMemFloor : bytes;
      if (floor > raw_budget - u)
        floor = raw_budget - u;
      bytes -= u;
      if (bytes < floor)
        bytes = floor;
    }
  }

  return static_cast<uint32_t>(bytes) & 0xfff00000u;
}

} // namespace dxmt
