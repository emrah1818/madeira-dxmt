#pragma once

/* fix: aau-draw-cost-trace (kind: trace, log only)
 *
 * [draw-cost] per-frame command census. Written for A.A.U. Black Site
 * (Unity 2022.3 HDRP, D3D11): tree scenes run 2,300-2,900 draws per frame at
 * about 30 us of GPU per draw on an iPad M4, at any resolution, so the cost is
 * per draw, not per pixel. This trace counts what each frame hands to Metal
 * (passes, PSO changes, binds, barriers, draws per pass) and what the game
 * uploads (dynamic constant-buffer Maps, buffer UpdateSubresource) so a log
 * reader can see where the per-draw work goes.
 *
 * OFF unless env MADEIRA_DRAW_COST_TRACE=1 (set only in that game's own
 * config). Off, every hook is one predictable branch on a cached bool and
 * nothing is counted or printed. Changes no rendering state either way.
 */

#include <atomic>
#include <cstdint>
#include "util_env.hpp"

namespace dxmt {

inline bool
DrawCostTraceOn() {
  static const bool on = env::getEnvVar("MADEIRA_DRAW_COST_TRACE") == "1";
  return on;
}

/* Bumped on the game thread (immediate context); taken by the encode thread
 * when it prints a [draw-cost] line. */
struct DrawCostGameCounters {
  std::atomic<uint64_t> cb_map_discard{0}, cb_map_nooverwrite{0}, cb_map_bytes{0};
  std::atomic<uint64_t> buf_map_discard{0}, buf_map_nooverwrite{0}, buf_map_bytes{0};
  std::atomic<uint64_t> cb_update{0}, cb_update_bytes{0}, buf_update{0}, buf_update_bytes{0};
};

inline DrawCostGameCounters g_draw_cost;

} // namespace dxmt
