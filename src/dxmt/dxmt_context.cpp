/*
 * Copyright 2026 Feifan He for CodeWeavers
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301, USA
 */

#include "dxmt_context.hpp"
#if defined(__i386__)  /* madeira-bcd: 32-bit (i386) builds only, as the fork shipped it */
#include <cstring>
#endif
#include "Metal.hpp"
#include "dxmt_command_queue.hpp"
#include "dxmt_deptrack.hpp"
#include "dxmt_format.hpp"
#include "dxmt_occlusion_query.hpp"
#include "dxmt_presenter.hpp"
#include "wsi_platform.hpp"
#include <cstdint>
#include <cfloat>
#include "dxmt_mem_census.hpp"
#include "config/config.hpp"   /* ml754 */
#include "util_madeira_switch.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>    /* aau-draw-cost-trace */
#include <cstdio>    /* aau-draw-cost-trace */
#include "dxmt_draw_cost.hpp"   /* aau-draw-cost-trace */
#include <mutex>           /* aau-compute-pass-trace */
#include <string>          /* aau-compute-pass-trace */
#include <unordered_map>   /* aau-compute-pass-trace */
#include <vector>          /* aau-compute-pass-trace */

namespace dxmt {

/* fix: aau-draw-cost-trace (trace, log only; off unless MADEIRA_DRAW_COST_TRACE=1).
 * See dxmt_draw_cost.hpp. Everything below runs on the encode thread only:
 * the frame census is taken from the encoder lists flushCommands is about to
 * hand to Metal (after DXMT's own encoder merging), so it counts exactly what
 * Metal is asked to do. One pair of [draw-cost] lines per 64 frames. */
namespace {

enum DcK : unsigned {
  DcRender, DcRenderEmpty, DcCompute, DcBlit, DcClear, DcResolve, DcOtherEnc, DcFlush,
  DcDraw, DcDrawIndexed, DcDrawIndirect, DcDrawMesh, DcDrawGS, DcDrawTS,
  DcPSO, DcDSSO, DcRaster, DcBufBind, DcBufOffset, DcTexBind, DcSampler, DcSetBytes, DcUseRes,
  DcBarrier, DcFenceWait, DcFenceUpdate, DcViewScissor, DcBlendStencil, DcOtherCmd,
  DcCDispatch, DcCPSO, DcCBuf, DcCTex, DcCBarrier, DcCUseRes, DcBlitCmd,
  DcArgbufBytes, DcCBTable, DcSRVTable,
  DcCount
};

struct DcPass {
  uint32_t draws, pso, binds, use_res, barriers;
  uint32_t width, height;
  uint8_t rts, color_load, color_store;
  bool depth;
};

constexpr unsigned kDcTop = 5;
constexpr uint64_t kDcWindow = 64;

struct DcFrame {
  uint64_t v[DcCount] = {};
  DcPass top[kDcTop] = {};
  unsigned ntop = 0;
};

struct DcState {
  uint64_t frame = ~0ull;
  DcFrame cur;
  DcFrame sum;
  DcFrame worst;
  uint64_t frames = 0;
  double prepare_ms = 0, flush_ms = 0;
  uint64_t cmdbufs = 0, syncs = 0, merged = 0;
  std::chrono::steady_clock::time_point window_start{};
};

DcState g_dc;

void
DcAddPass(DcFrame &f, const DcPass &p) {
  unsigned at = f.ntop;
  while (at > 0 && f.top[at - 1].draws < p.draws)
    at--;
  if (at >= kDcTop)
    return;
  unsigned last = f.ntop < kDcTop ? f.ntop : kDcTop - 1;
  for (unsigned i = last; i > at; i--)
    f.top[i] = f.top[i - 1];
  f.top[at] = p;
  if (f.ntop < kDcTop)
    f.ntop++;
}

void
DcCountRender(DcFrame &f, RenderEncoderData *data) {
  DcPass p = {};
  for (auto *c = (wmtcmd_base *)data->cmd_head.next.get(); c; c = (wmtcmd_base *)c->next.get()) {
    switch ((WMTRenderCommandType)c->type) {
    case WMTRenderCommandNop:
      break;
    case WMTRenderCommandDraw:
      f.v[DcDraw]++, p.draws++;
      break;
    case WMTRenderCommandDrawIndexed:
      f.v[DcDraw]++, f.v[DcDrawIndexed]++, p.draws++;
      break;
    case WMTRenderCommandDrawIndirect:
    case WMTRenderCommandDrawIndexedIndirect:
      f.v[DcDraw]++, f.v[DcDrawIndirect]++, p.draws++;
      break;
    case WMTRenderCommandDrawMeshThreadgroups:
    case WMTRenderCommandDrawMeshThreadgroupsIndirect:
      f.v[DcDraw]++, f.v[DcDrawMesh]++, p.draws++;
      break;
    case WMTRenderCommandDXMTGeometryDraw:
    case WMTRenderCommandDXMTGeometryDrawIndexed:
    case WMTRenderCommandDXMTGeometryDrawIndirect:
    case WMTRenderCommandDXMTGeometryDrawIndexedIndirect:
      f.v[DcDraw]++, f.v[DcDrawGS]++, p.draws++;
      break;
    case WMTRenderCommandDXMTTessellationMeshDraw:
    case WMTRenderCommandDXMTTessellationMeshDrawIndexed:
    case WMTRenderCommandDXMTTessellationMeshDrawIndirect:
    case WMTRenderCommandDXMTTessellationMeshDrawIndexedIndirect:
      f.v[DcDraw]++, f.v[DcDrawTS]++, p.draws++;
      break;
    case WMTRenderCommandSetPSO:
      f.v[DcPSO]++, p.pso++;
      break;
    case WMTRenderCommandSetDSSO:
    case WMTRenderCommandSetDepthStencilState:
      f.v[DcDSSO]++;
      break;
    case WMTRenderCommandSetRasterizerState:
      f.v[DcRaster]++;
      break;
    case WMTRenderCommandSetVertexBuffer:
    case WMTRenderCommandSetFragmentBuffer:
    case WMTRenderCommandSetMeshBuffer:
    case WMTRenderCommandSetObjectBuffer:
      f.v[DcBufBind]++, p.binds++;
      break;
    case WMTRenderCommandSetVertexBufferOffset:
    case WMTRenderCommandSetFragmentBufferOffset:
    case WMTRenderCommandSetMeshBufferOffset:
    case WMTRenderCommandSetObjectBufferOffset:
      f.v[DcBufOffset]++, p.binds++;
      break;
    case WMTRenderCommandSetFragmentTexture:
    case WMTRenderCommandSetVertexTexture:
      f.v[DcTexBind]++, p.binds++;
      break;
    case WMTRenderCommandSetFragmentSamplerState:
    case WMTRenderCommandSetVertexSamplerState:
      f.v[DcSampler]++;
      break;
    case WMTRenderCommandSetFragmentBytes:
      f.v[DcSetBytes]++;
      break;
    case WMTRenderCommandUseResource:
      f.v[DcUseRes]++, p.use_res++;
      break;
    case WMTRenderCommandMemoryBarrier:
      f.v[DcBarrier]++, p.barriers++;
      break;
    case WMTRenderCommandWaitForFence:
      f.v[DcFenceWait]++;
      break;
    case WMTRenderCommandUpdateFence:
      f.v[DcFenceUpdate]++;
      break;
    case WMTRenderCommandSetViewports:
    case WMTRenderCommandSetScissorRects:
    case WMTRenderCommandSetViewport:
    case WMTRenderCommandSetScissorRect:
      f.v[DcViewScissor]++;
      break;
    case WMTRenderCommandSetBlendFactorAndStencilRef:
    case WMTRenderCommandSetBlendFactor:
    case WMTRenderCommandSetStencilRef:
      f.v[DcBlendStencil]++;
      break;
    default:
      f.v[DcOtherCmd]++;
      break;
    }
  }
  f.v[DcRender]++;
  if (!p.draws)
    f.v[DcRenderEmpty]++;
  p.width = data->render_target_width;
  p.height = data->render_target_height;
  p.rts = data->render_target_count;
  p.depth = data->depth.attachment ? true : false;
  p.color_load = data->colors[0].attachment ? (uint8_t)data->colors[0].load_action : 0xff;
  p.color_store = data->colors[0].attachment ? (uint8_t)data->colors[0].store_action : 0xff;
  DcAddPass(f, p);
}

void
DcCountCompute(DcFrame &f, ComputeEncoderData *data) {
  f.v[DcCompute]++;
  for (auto *c = (wmtcmd_base *)data->cmd_head.next.get(); c; c = (wmtcmd_base *)c->next.get()) {
    switch ((WMTComputeCommandType)c->type) {
    case WMTComputeCommandDispatch:
    case WMTComputeCommandDispatchIndirect:
    case WMTComputeCommandDispatchThreads:
      f.v[DcCDispatch]++;
      break;
    case WMTComputeCommandSetPSO:
      f.v[DcCPSO]++;
      break;
    case WMTComputeCommandSetBuffer:
    case WMTComputeCommandSetBufferOffset:
    case WMTComputeCommandSetBytes:
      f.v[DcCBuf]++;
      break;
    case WMTComputeCommandSetTexture:
      f.v[DcCTex]++;
      break;
    case WMTComputeCommandMemoryBarrier:
      f.v[DcCBarrier]++;
      break;
    case WMTComputeCommandUseResource:
      f.v[DcCUseRes]++;
      break;
    default:
      break;
    }
  }
}

void
DcCountBlit(DcFrame &f, BlitEncoderData *data) {
  f.v[DcBlit]++;
  for (auto *c = (wmtcmd_base *)data->cmd_head.next.get(); c; c = (wmtcmd_base *)c->next.get())
    if (c->type != WMTBlitCommandNop)
      f.v[DcBlitCmd]++;
}

void
DcCountEncoder(DcFrame &f, EncoderData *e) {
  switch (e->type) {
  case EncoderType::Null:
    break;
  case EncoderType::Render:
    DcCountRender(f, static_cast<RenderEncoderData *>(e));
    break;
  case EncoderType::Compute:
    DcCountCompute(f, static_cast<ComputeEncoderData *>(e));
    break;
  case EncoderType::Blit:
    DcCountBlit(f, static_cast<BlitEncoderData *>(e));
    break;
  case EncoderType::Clear:
    f.v[DcClear]++;
    break;
  case EncoderType::Resolve:
    f.v[DcResolve]++;
    break;
  default:
    f.v[DcOtherEnc]++;
    break;
  }
}

/* MADEIRA (draw-cost-split-1): Wine keeps each thread's debug line in a 1020
 * byte buffer and raises STATUS_BUFFER_OVERFLOW (0x80000005) when one line is
 * longer (dlls/ntdll/thread.c append_output). The first [draw-cost] summary
 * line is about 1,070 bytes, so on 203 it killed A.A.U. at its first window:
 * `0174:err:thread:append_output debug buffer overflow:` then
 * `[exc] ml811 code=80000005 ... tid=0174` (Dec 13 logs, both runs).
 * Print in pieces of at most 700 bytes, cut at a '|' or ';' where possible;
 * every piece after the first starts with "[draw-cost] ...". */
static void
DcEmit(const char *text) {
  const size_t kMax = 700;
  const size_t len = strlen(text);
  size_t pos = 0;
  bool first = true;
  while (pos < len) {
    size_t n = std::min(kMax, len - pos);
    if (pos + n < len) {
      size_t cut = n;
      while (cut > kMax / 2 && text[pos + cut] != '|' && text[pos + cut] != ';')
        cut--;
      if (cut > kMax / 2)
        n = cut + 1;
    }
    std::string piece = first ? std::string() : std::string("[draw-cost] ...");
    piece.append(text + pos, n);
    ERR(piece);
    pos += n;
    first = false;
  }
}

void
DcPrint(DcState &s) {
  const double n = double(s.frames);
  const uint64_t *v = s.sum.v;
  auto pf = [&](unsigned k) { return double(v[k]) / n; };
  const double draws = double(v[DcDraw]);
  auto pd = [&](unsigned k) { return draws > 0 ? double(v[k]) / draws : 0.0; };
  const double wall_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s.window_start).count();
  const double real_passes = double(v[DcRender] - v[DcRenderEmpty]);
  char line[2048];
  snprintf(
      line, sizeof(line),
      "[draw-cost] rev=draw-cost-1 %.0f frames in %.0f ms (%.1f fps) | passes/frame: render %.1f (no draws %.1f), "
      "compute %.1f, blit %.1f, clear %.1f, resolve %.1f, other %.1f; flushes %.1f | draws/frame %.0f (indexed %.0f, "
      "indirect %.0f, mesh %.0f, GS %.0f, tess %.0f; worst frame %llu), draws per drawing pass %.1f | Metal cmds/frame: "
      "PSO %.0f, depth-stencil %.0f, raster %.0f, buffer binds %.0f, buffer offset binds %.0f, texture binds %.0f, "
      "samplers %.0f, setBytes %.0f, useResource %.0f, barriers %.1f, fence wait %.1f update %.1f, viewport+scissor %.0f, "
      "blend/stencil ref %.0f, other %.0f | per draw: PSO %.2f, binds %.2f, useResource %.2f, barriers %.3f | "
      "compute/frame: dispatch %.1f, PSO %.1f, buffers %.1f, textures %.1f, barriers %.1f, useResource %.1f | "
      "blit cmds/frame %.1f | argument buffers %.0f KB/frame, CB tables encoded %.0f/frame, SRV tables encoded %.0f/frame | "
      "game uploads/frame: CB Map discard %.0f, no-overwrite %.0f, %.0f KB; other dynamic Map discard %.0f, "
      "no-overwrite %.0f, %.0f KB; UpdateSubresource CB %.0f (%.0f KB), other buffers %.0f (%.0f KB) | "
      "encode thread ms/frame: prepare %.2f, flush %.2f; cmdbufs/frame %.2f, syncs/frame %.2f, passes merged/frame %.1f",
      n, wall_ms, wall_ms > 0 ? n * 1000.0 / wall_ms : 0.0, pf(DcRender), pf(DcRenderEmpty), pf(DcCompute), pf(DcBlit),
      pf(DcClear), pf(DcResolve), pf(DcOtherEnc), pf(DcFlush), pf(DcDraw), pf(DcDrawIndexed), pf(DcDrawIndirect),
      pf(DcDrawMesh), pf(DcDrawGS), pf(DcDrawTS), (unsigned long long)s.worst.v[DcDraw],
      real_passes > 0 ? draws / real_passes : 0.0, pf(DcPSO), pf(DcDSSO), pf(DcRaster), pf(DcBufBind), pf(DcBufOffset),
      pf(DcTexBind), pf(DcSampler), pf(DcSetBytes), pf(DcUseRes), pf(DcBarrier), pf(DcFenceWait), pf(DcFenceUpdate),
      pf(DcViewScissor), pf(DcBlendStencil), pf(DcOtherCmd), pd(DcPSO),
      pd(DcBufBind) + pd(DcBufOffset) + pd(DcTexBind), pd(DcUseRes), pd(DcBarrier), pf(DcCDispatch), pf(DcCPSO),
      pf(DcCBuf), pf(DcCTex), pf(DcCBarrier), pf(DcCUseRes), pf(DcBlitCmd), pf(DcArgbufBytes) / 1024.0, pf(DcCBTable),
      pf(DcSRVTable), double(g_draw_cost.cb_map_discard.exchange(0)) / n,
      double(g_draw_cost.cb_map_nooverwrite.exchange(0)) / n, double(g_draw_cost.cb_map_bytes.exchange(0)) / n / 1024.0,
      double(g_draw_cost.buf_map_discard.exchange(0)) / n, double(g_draw_cost.buf_map_nooverwrite.exchange(0)) / n,
      double(g_draw_cost.buf_map_bytes.exchange(0)) / n / 1024.0, double(g_draw_cost.cb_update.exchange(0)) / n,
      double(g_draw_cost.cb_update_bytes.exchange(0)) / n / 1024.0, double(g_draw_cost.buf_update.exchange(0)) / n,
      double(g_draw_cost.buf_update_bytes.exchange(0)) / n / 1024.0, s.prepare_ms / n, s.flush_ms / n,
      double(s.cmdbufs) / n, double(s.syncs) / n, double(s.merged) / n
  );
  DcEmit(line);

  /* The busiest render passes of the frame with the most draws in this window.
   * load/store are Metal's: load 0 dontcare 1 load 2 clear, store 0 dontcare
   * 1 store (2+ resolve variants); 255 = no colour target 0. */
  int at = snprintf(
      line, sizeof(line), "[draw-cost] top passes of the worst frame (%llu draws, %llu render passes):",
      (unsigned long long)s.worst.v[DcDraw], (unsigned long long)s.worst.v[DcRender]
  );
  for (unsigned i = 0; i < s.worst.ntop && at > 0 && at < (int)sizeof(line); i++) {
    const DcPass &p = s.worst.top[i];
    at += snprintf(
        line + at, sizeof(line) - at, " %u) %u draws, %u PSO, %u binds, %u useResource, %u barriers, %ux%u, %u RT%s, c0 load %u store %u;",
        i + 1, p.draws, p.pso, p.binds, p.use_res, p.barriers, p.width, p.height, (unsigned)p.rts,
        p.depth ? " +depth" : "", (unsigned)p.color_load, (unsigned)p.color_store
    );
  }
  DcEmit(line);
}

void
DcEndFrame(DcState &s, CommandQueue &queue) {
  if (s.frame == ~0ull)
    return;
  const FrameStatistics &st = queue.statistics.at(s.frame);
  s.prepare_ms += std::chrono::duration<double, std::milli>(st.encode_prepare_interval).count();
  s.flush_ms += std::chrono::duration<double, std::milli>(st.encode_flush_interval).count();
  s.cmdbufs += st.command_buffer_count;
  s.syncs += st.sync_count;
  s.merged += st.render_pass_optimized + st.clear_pass_optimized + st.resolve_pass_optimized;
  for (unsigned k = 0; k < DcCount; k++)
    s.sum.v[k] += s.cur.v[k];
  if (!s.frames || s.cur.v[DcDraw] > s.worst.v[DcDraw])
    s.worst = s.cur;
  s.frames++;
  s.cur = DcFrame{};
  if (s.frames >= kDcWindow) {
    DcPrint(s);
    s.sum = DcFrame{};
    s.worst = DcFrame{};
    s.frames = 0;
    s.prepare_ms = s.flush_ms = 0;
    s.cmdbufs = s.syncs = s.merged = 0;
    s.window_start = std::chrono::steady_clock::now();
  }
}

DcFrame &
DcCur(uint64_t frame_id, CommandQueue &queue) {
  if (frame_id != g_dc.frame) {
    if (g_dc.frame == ~0ull) {
      g_dc.window_start = std::chrono::steady_clock::now();
      ERR("[draw-cost] rev=draw-cost-1 on (MADEIRA_DRAW_COST_TRACE=1): two [draw-cost] lines per ", kDcWindow,
          " frames; env.MADEIRA_DRAW_COST_TRACE = 0 turns it off");
    }
    DcEndFrame(g_dc, queue);
    g_dc.frame = frame_id;
  }
  return g_dc.cur;
}

} // namespace

/* fix: aau-compute-pass-trace (rev=compute-pass-trace-1; trace, log only, off
 * unless MADEIRA_COMPUTE_PASS_TRACE=1; credit camhawk).
 *
 * Evidence (205 iPhone log, A.A.U. Black Site, Unity 2022.3 HDRP on D3D11):
 * 15 fps, GPU 51.6 ms/frame; GPU ~796 ms/s = compute 456 + vertex 161 +
 * fragment 179 (pass-time-1). About 930 compute passes/s of 0.14-0.6 ms each,
 * the top one 1643/s x 0.355 ms, ~60 compute encoders a frame. DXMT never
 * merges two compute encoders: flushCommands' optimizer only moves Clear and
 * Render encoders, and every compute encoder is its own Metal encoder
 * (concurrent dispatch) with its own fence wait/update.
 *
 * This counts, from the encoder list flushCommands is about to hand to Metal
 * (after DXMT's own merging), for every compute encoder: its dispatches (per
 * dispatch: pipeline handle, grid, threads per group, kind), the encoder
 * right before and after it, and for each compute encoder that directly
 * follows another compute encoder (a merge candidate) what would stop a merge
 * (MadeiraComputeMergeBlocker below, the same test pass-merge-compute uses).
 * About every 3 s it prints four [compute-pass] lines, each under 360
 * characters (Wine kills the process on a debug line over 1020 bytes). It
 * changes no GPU work. Off: one cached-bool branch per flush. */
namespace {

enum CptKind : unsigned { CptNone, CptCompute, CptRender, CptClear, CptBlit, CptResolve, CptPresent, CptOther, CptKinds };
const char *const kCptKindName[CptKinds] = {"none",    "compute", "render",  "clear",
                                            "blit",    "resolve", "present", "other"};

CptKind
CptKindOf(const EncoderData *e) {
  if (!e)
    return CptNone;
  switch (e->type) {
  case EncoderType::Compute:
    return CptCompute;
  case EncoderType::Render:
    return CptRender;
  case EncoderType::Clear:
    return CptClear;
  case EncoderType::Blit:
    return CptBlit;
  case EncoderType::Resolve:
    return CptResolve;
  case EncoderType::Present:
    return CptPresent;
  default:
    return CptOther;
  }
}

/* Why two adjacent compute encoders (c0 then c1, nothing but merged-away
 * encoders between them) can not be one Metal compute encoder. CptOk = they
 * can: c1's commands go after a memory barrier and a re-bind of c1's argument
 * buffer, c1's fence waits move to the start and its fence update to the end. */
enum CptBlock : unsigned { CptOk, CptFence2Way, CptFenceCmd, CptIndirect, CptNoPSO, CptI386, CptBlockCount };

CptBlock
MadeiraComputeMergeBlocker(ComputeEncoderData *c0, ComputeEncoderData *c1) {
#if defined(__i386__)
  /* 32-bit commands can carry argument buffer GPU addresses (madeira-bcd). */
  (void)c0;
  (void)c1;
  return CptI386;
#else
  /* Fence slots are recycled (256 of them): c0 waiting on a slot c1 updates
   * can not be expressed by one encoder. */
  if (c0->fence_wait.intersectedWith(c1->fence_update))
    return CptFence2Way;
  bool pso = false;
  for (auto *c = (wmtcmd_base *)c1->cmd_head.next.get(); c; c = (wmtcmd_base *)c->next.get()) {
    switch ((WMTComputeCommandType)c->type) {
    case WMTComputeCommandSetPSO:
      pso = true;
      break;
    case WMTComputeCommandDispatch:
    case WMTComputeCommandDispatchThreads:
      /* winemetal keeps threads-per-group from the last SetPSO of the same
       * command list; c1 must set its own before its first dispatch. */
      if (!pso)
        return CptNoPSO;
      break;
    case WMTComputeCommandDispatchIndirect:
    case WMTComputeCommandExecuteCommandsInBuffer:
      /* arguments may come from c0's writes; not sure a barrier covers it */
      return CptIndirect;
    case WMTComputeCommandWaitForFence:
    case WMTComputeCommandUpdateFence:
      return CptFenceCmd;
    default:
      break;
    }
  }
  return CptOk;
#endif
}

/* fix: aau-compute-pass-merge (rev=pass-merge-compute-1), see
 * madeiraMergeAdjacentCompute. Off unless MADEIRA_PASS_MERGE_COMPUTE=1 (any
 * value but 0); never in the 32-bit (i386) build. */
bool
MadeiraPassMergeComputeOn() {
#if defined(__i386__)
  return false;
#else
  static const bool on = [] {
    const std::string value = env::getEnvVar("MADEIRA_PASS_MERGE_COMPUTE");
    const bool enabled = !value.empty() && value != "0";
    if (enabled)
      Logger::info("[pass-merge] rev=pass-merge-compute-1 on (MADEIRA_PASS_MERGE_COMPUTE=0 or unset turns it off)");
    return enabled;
  }();
  return on;
#endif
}

struct CptShape {
  uint64_t gx, gy, gz;
  uint64_t tx, ty, tz;
  char kind; /* g = threadgroups, t = threads, i = indirect */
  uint64_t n;
};

constexpr unsigned kCptShapes = 4;
constexpr size_t kCptMaxPipes = 4096;
constexpr double kCptWindowSec = 3.0;

struct CptPipe {
  uint64_t n = 0;
  CptShape shapes[kCptShapes] = {};
  unsigned nshapes = 0;
};

struct CptState {
  bool started = false;
  std::chrono::steady_clock::time_point window_start{};
  uint64_t flushes = 0, encoders = 0, empty = 0, max_per_enc = 0;
  uint64_t disp_groups = 0, disp_threads = 0, disp_indirect = 0;
  uint64_t pairs = 0, pipes_dropped = 0;
  uint64_t block[CptBlockCount] = {};
  uint64_t before[CptKinds] = {}, after[CptKinds] = {};
  std::unordered_map<uint64_t, CptPipe> pipes;
};

CptState g_cpt;
std::mutex g_cpt_mutex;

bool
MadeiraComputePassTraceOn() {
  static const bool on = [] {
    const std::string value = env::getEnvVar("MADEIRA_COMPUTE_PASS_TRACE");
    const bool enabled = !value.empty() && value != "0";
    if (enabled)
      Logger::info(
          "[compute-pass] rev=compute-pass-trace-1 on (MADEIRA_COMPUTE_PASS_TRACE=0 or unset turns it off); "
          "4 lines every ~3 s; every DXMT compute encoder is a concurrent-dispatch Metal encoder"
      );
    return enabled;
  }();
  return on;
}

void
CptLog(const char *line) {
  Logger::info(std::string(line));
}

void
CptAddShape(uint64_t pso, char kind, const WMTSize &grid, uint64_t tx, uint64_t ty, uint64_t tz) {
  auto it = g_cpt.pipes.find(pso);
  if (it == g_cpt.pipes.end()) {
    if (g_cpt.pipes.size() >= kCptMaxPipes) {
      g_cpt.pipes_dropped++;
      return;
    }
    it = g_cpt.pipes.emplace(pso, CptPipe{}).first;
  }
  CptPipe &p = it->second;
  p.n++;
  for (unsigned i = 0; i < p.nshapes; i++) {
    CptShape &s = p.shapes[i];
    if (s.kind == kind && s.gx == grid.width && s.gy == grid.height && s.gz == grid.depth && s.tx == tx &&
        s.ty == ty && s.tz == tz) {
      s.n++;
      return;
    }
  }
  if (p.nshapes < kCptShapes)
    p.shapes[p.nshapes++] = CptShape{grid.width, grid.height, grid.depth, tx, ty, tz, kind, 1};
}

void
CptCountDispatches(ComputeEncoderData *data) {
  uint64_t pso = 0, tx = 0, ty = 0, tz = 0, n = 0;
  for (auto *c = (wmtcmd_base *)data->cmd_head.next.get(); c; c = (wmtcmd_base *)c->next.get()) {
    switch ((WMTComputeCommandType)c->type) {
    case WMTComputeCommandSetPSO: {
      auto *body = (wmtcmd_compute_setpso *)c;
      pso = (uint64_t)body->pso;
      tx = body->threadgroup_size.width;
      ty = body->threadgroup_size.height;
      tz = body->threadgroup_size.depth;
      break;
    }
    case WMTComputeCommandDispatch:
      n++, g_cpt.disp_groups++;
      CptAddShape(pso, 'g', ((wmtcmd_compute_dispatch *)c)->size, tx, ty, tz);
      break;
    case WMTComputeCommandDispatchThreads:
      n++, g_cpt.disp_threads++;
      CptAddShape(pso, 't', ((wmtcmd_compute_dispatch *)c)->size, tx, ty, tz);
      break;
    case WMTComputeCommandDispatchIndirect:
      n++, g_cpt.disp_indirect++;
      CptAddShape(pso, 'i', WMTSize{0, 0, 0}, tx, ty, tz);
      break;
    default:
      break;
    }
  }
  if (!n)
    g_cpt.empty++;
  if (n > g_cpt.max_per_enc)
    g_cpt.max_per_enc = n;
}

void
CptPrint(double sec) {
  char line[360];
  auto rate = [&](uint64_t v) { return double(v) / sec; };
  const uint64_t disp = g_cpt.disp_groups + g_cpt.disp_threads + g_cpt.disp_indirect;
  snprintf(
      line, sizeof(line),
      "[compute-pass] %.1fs enc/s=%.1f disp/s=%.1f (grp %.1f thr %.1f ind %.1f) empty-enc/s=%.1f disp/enc=%.2f "
      "max=%llu flush/s=%.1f cc-pairs/s=%.1f: ok=%.1f fence2way=%.1f fence-cmd=%.1f indirect=%.1f no-pso=%.1f "
      "i386=%.1f",
      sec, rate(g_cpt.encoders), rate(disp), rate(g_cpt.disp_groups), rate(g_cpt.disp_threads),
      rate(g_cpt.disp_indirect), rate(g_cpt.empty), g_cpt.encoders ? double(disp) / double(g_cpt.encoders) : 0.0,
      (unsigned long long)g_cpt.max_per_enc, rate(g_cpt.flushes), rate(g_cpt.pairs), rate(g_cpt.block[CptOk]),
      rate(g_cpt.block[CptFence2Way]), rate(g_cpt.block[CptFenceCmd]), rate(g_cpt.block[CptIndirect]),
      rate(g_cpt.block[CptNoPSO]), rate(g_cpt.block[CptI386])
  );
  CptLog(line);

  int at = snprintf(line, sizeof(line), "[compute-pass] before/s");
  for (unsigned k = 0; k < CptKinds && at > 0 && at < (int)sizeof(line); k++)
    at += snprintf(line + at, sizeof(line) - at, " %s=%.1f", kCptKindName[k], rate(g_cpt.before[k]));
  if (at > 0 && at < (int)sizeof(line))
    at += snprintf(line + at, sizeof(line) - at, " | after/s");
  for (unsigned k = 0; k < CptKinds && at > 0 && at < (int)sizeof(line); k++)
    at += snprintf(line + at, sizeof(line) - at, " %s=%.1f", kCptKindName[k], rate(g_cpt.after[k]));
  CptLog(line);

  /* Top 8 pipelines by dispatches/s, in two lines of four, each with its most
   * common grid and threads per group and that shape's share of its dispatches. */
  std::vector<std::pair<uint64_t, const CptPipe *>> top;
  top.reserve(g_cpt.pipes.size());
  for (auto &entry : g_cpt.pipes)
    top.emplace_back(entry.first, &entry.second);
  const size_t ntop = std::min<size_t>(8, top.size());
  std::partial_sort(top.begin(), top.begin() + ntop, top.end(), [](auto &a, auto &b) {
    return a.second->n > b.second->n;
  });
  for (size_t half = 0; half < ntop; half += 4) {
    at = snprintf(
        line, sizeof(line), "[compute-pass] top%zu-%zu of %zu pipes%s:", half + 1, std::min(ntop, half + 4),
        g_cpt.pipes.size(), g_cpt.pipes_dropped ? " (+dropped)" : ""
    );
    for (size_t i = half; i < std::min(ntop, half + 4) && at > 0 && at < (int)sizeof(line); i++) {
      const CptPipe &p = *top[i].second;
      const CptShape *best = nullptr;
      for (unsigned s = 0; s < p.nshapes; s++)
        if (!best || p.shapes[s].n > best->n)
          best = &p.shapes[s];
      if (!best)
        continue;
      at += snprintf(
          line + at, sizeof(line) - at, " #%zu pso=%llx %.1f/s %llux%llux%llu%c tpg %llux%llux%llu %.0f%%;", i + 1,
          (unsigned long long)top[i].first, rate(p.n), (unsigned long long)best->gx, (unsigned long long)best->gy,
          (unsigned long long)best->gz, best->kind, (unsigned long long)best->tx, (unsigned long long)best->ty,
          (unsigned long long)best->tz, p.n ? 100.0 * double(best->n) / double(p.n) : 0.0
      );
    }
    CptLog(line);
  }
}

/* Called from flushCommands (encode thread) with the final encoder list. */
void
CptCensus(EncoderData **encoders, unsigned count) {
  std::lock_guard<std::mutex> lock(g_cpt_mutex);
  const auto now = std::chrono::steady_clock::now();
  if (!g_cpt.started) {
    g_cpt.started = true;
    g_cpt.window_start = now;
  }
  g_cpt.flushes++;
  EncoderData *prev = nullptr;
  for (unsigned k = 0; k < count; k++) {
    EncoderData *e = encoders[k];
    if (e->type == EncoderType::Null)
      continue;
    if (prev && prev->type == EncoderType::Compute)
      g_cpt.after[CptKindOf(e)]++;
    if (e->type == EncoderType::Compute) {
      auto c = static_cast<ComputeEncoderData *>(e);
      g_cpt.encoders++;
      g_cpt.before[CptKindOf(prev)]++;
      if (prev && prev->type == EncoderType::Compute) {
        g_cpt.pairs++;
        g_cpt.block[MadeiraComputeMergeBlocker(static_cast<ComputeEncoderData *>(prev), c)]++;
      }
      CptCountDispatches(c);
    }
    prev = e;
  }
  if (prev && prev->type == EncoderType::Compute)
    g_cpt.after[CptNone]++;

  const double sec = std::chrono::duration<double>(now - g_cpt.window_start).count();
  if (sec >= kCptWindowSec) {
    CptPrint(sec);
    g_cpt = CptState{};
    g_cpt.started = true;
    g_cpt.window_start = now;
  }
}

} // namespace

ArgumentEncodingContext::ArgumentEncodingContext(CommandQueue &queue, WMT::Device device, InternalCommandLibrary &lib) :
    device_(device),
    queue_(queue),
    lib(lib),
    emulated_cmd(device, lib, *this),
    clear_rt_cmd(device, *this),
    blit_depth_stencil_cmd(device, lib, *this),
    clear_uav_cmd(device, *this),
    mv_scale_cmd(device, lib, *this),
    resolve_texture_cmd(device, lib, *this),
    stretch_blit_cmd(device, lib, *this),
    tile_barrier_cmd(device, lib, *this),
    timestamp_state_(device) {
  dummy_sampler_info_.support_argument_buffers = true;
  dummy_sampler_info_.border_color = WMTSamplerBorderColorTransparentBlack;
  dummy_sampler_info_.compare_function = WMTCompareFunctionNever;
  dummy_sampler_info_.normalized_coords = true;
  dummy_sampler_info_.r_address_mode = WMTSamplerAddressModeClampToEdge;
  dummy_sampler_info_.s_address_mode = WMTSamplerAddressModeClampToEdge;
  dummy_sampler_info_.t_address_mode = WMTSamplerAddressModeClampToEdge;
  dummy_sampler_info_.min_filter = WMTSamplerMinMagFilterNearest;
  dummy_sampler_info_.mag_filter = WMTSamplerMinMagFilterNearest;
  dummy_sampler_info_.mip_filter = WMTSamplerMipFilterNotMipmapped;
  dummy_sampler_info_.lod_min_clamp = 0.0f;
  dummy_sampler_info_.lod_max_clamp = FLT_MAX;
  dummy_sampler_info_.max_anisotroy = 1;
  dummy_sampler_info_.lod_average = false;
  dummy_sampler_ = device.newSamplerState(dummy_sampler_info_);
  dummy_cbuffer_host_ = wsi::aligned_malloc(65536, DXMT_PAGE_SIZE);
  dummy_cbuffer_info_.length = 65536;
  dummy_cbuffer_info_.memory.set(dummy_cbuffer_host_);
  dummy_cbuffer_info_.options = WMTResourceOptionCPUCacheModeWriteCombined | WMTResourceStorageModeShared |
                                WMTResourceHazardTrackingModeUntracked;
  dummy_cbuffer_ = device.newBuffer(dummy_cbuffer_info_);
  mem_census_add(MEMOWN_CONTEXT, dummy_cbuffer_info_.length);  /* ml677 */
  std::memset(dummy_cbuffer_info_.memory.get(), 0, 65536);
  cpu_buffer_chunks_.emplace_back();
  barrier_event_ = device_.newEvent();
  for (unsigned i = 0; i < kParityLane; i++) {
    fence_pool_[i] = device.newFence();
  }
};

ArgumentEncodingContext::~ArgumentEncodingContext() {
  wsi::aligned_free(dummy_cbuffer_host_);
};

template void ArgumentEncodingContext::encodeVertexBuffers<PipelineKind::Ordinary>(uint32_t slot_mask, uint64_t argument_buffer_offset);
template void ArgumentEncodingContext::encodeVertexBuffers<PipelineKind::Tessellation>(uint32_t slot_mask, uint64_t argument_buffer_offset);
template void ArgumentEncodingContext::encodeVertexBuffers<PipelineKind::Geometry>(uint32_t slot_mask, uint64_t argument_buffer_offset);

template <PipelineKind kind>
void
ArgumentEncodingContext::encodeVertexBuffers(uint32_t slot_mask, uint64_t offset) {
  struct VERTEX_BUFFER_ENTRY {
    uint64_t buffer_handle;
    uint32_t stride;
    uint32_t length;
  };
  uint32_t max_slot = 32 - __builtin_clz(slot_mask);

  VERTEX_BUFFER_ENTRY *entries = getMappedArgumentBuffer<VERTEX_BUFFER_ENTRY>(offset);

  for (unsigned slot = 0, index = 0; slot < max_slot; slot++) {
    if (!(slot_mask & (1 << slot)))
      continue;
    auto &state = vbuf_[slot];
    auto &buffer = state.buffer;
    if (!buffer.ptr()) {
      entries[index].buffer_handle = 0;
      entries[index].stride = 0;
      entries[index++].length = 0;
      continue;
    }
    auto valid_length = buffer->length() > state.offset ? buffer->length() - state.offset : 0;
    auto [buffer_alloc, buffer_offset] =
        access<PipelineStage::Vertex>(buffer, state.offset, valid_length, ResourceAccess::Read);
    entries[index].buffer_handle = buffer_alloc->gpuAddress() + buffer_offset + state.offset;
    entries[index].stride = state.stride;
    entries[index++].length = valid_length;
    // FIXME: did we intended to use the whole buffer?
    makeResident<PipelineStage::Vertex, kind>(buffer.ptr());
  };
  {
    auto &cmd = encodeRenderCommand<wmtcmd_render_setbufferoffset>();
    cmd.offset = getFinalArgumentBufferOffset(offset);
    cmd.index = SM50_BINDING_INDEX_VERTEX_BUFFER;
    if constexpr (kind == PipelineKind::Geometry || kind == PipelineKind::Tessellation)
      cmd.type = WMTRenderCommandSetObjectBufferOffset;
    else
      cmd.type = WMTRenderCommandSetVertexBufferOffset;
  }
}
struct SO_BUFFER_ENTRY {
  uint64_t buffer_handle;
  uint64_t counter_handle;
};

template <>
void
ArgumentEncodingContext::encodeStreamOutputBuffers<PipelineKind::Ordinary>(uint64_t offset) {

  SO_BUFFER_ENTRY *entries = getMappedArgumentBuffer<SO_BUFFER_ENTRY>(offset);

  for (unsigned slot = 0; slot < kStreamOutputSlots; slot++) {
    auto &state = so_[slot];
    auto &buffer = state.buffer;
    if (!buffer.ptr()) {
      entries[slot].buffer_handle = 0;
      entries[slot].counter_handle = 0;
      continue;
    }
    auto [buffer_alloc, buffer_offset] = access<PipelineStage::Vertex>(buffer, state.offset, 0, ResourceAccess::Write);
    entries[slot].buffer_handle = buffer_alloc->gpuAddress() + buffer_offset + state.offset;
    entries[slot].counter_handle = 0; // TODO(stream-output): counter & buffer_filled_size
    makeResident<PipelineStage::Vertex, PipelineKind::Ordinary>(buffer.ptr(), false, true);
  };
  {
    auto &cmd = encodeRenderCommand<wmtcmd_render_setbufferoffset>();
    cmd.offset = getFinalArgumentBufferOffset(offset);
    cmd.index = SM50_BINDING_INDEX_STREAM_OUTPUT0;
    cmd.type = WMTRenderCommandSetVertexBufferOffset;
  }

  currentRenderEncoder()->use_emulated_so = 1;
}

template <>
void
ArgumentEncodingContext::encodeStreamOutputBuffers<PipelineKind::Tessellation>(uint64_t offset) {
  ERR("unimplemented stream output from tessellation pipeline");
}
template <>
void
ArgumentEncodingContext::encodeStreamOutputBuffers<PipelineKind::Geometry>(uint64_t offset) {
  ERR("unimplemented stream output from geometry pipeline");
}

#if defined(__i386__)  /* madeira-bcd: 32-bit (i386) builds only, as the fork shipped it */
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Vertex, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset, const uint32_t *short_cb
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Pixel, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset, const uint32_t *short_cb
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Vertex, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset, const uint32_t *short_cb
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Pixel, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset, const uint32_t *short_cb
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Hull, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset, const uint32_t *short_cb
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Domain, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset, const uint32_t *short_cb
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Compute, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset, const uint32_t *short_cb
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Vertex, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset, const uint32_t *short_cb
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Geometry, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset, const uint32_t *short_cb
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Pixel, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset, const uint32_t *short_cb
);
#else
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Vertex, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Pixel, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Vertex, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Pixel, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Hull, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Domain, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Compute, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Vertex, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Geometry, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeConstantBuffers<PipelineStage::Pixel, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *constant_buffers,
    uint64_t argument_buffer_offset
);
#endif

template <PipelineStage stage, PipelineKind kind>
void
#if defined(__i386__)  /* madeira-bcd: 32-bit (i386) builds only, as the fork shipped it */
ArgumentEncodingContext::encodeConstantBuffers(const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT * constant_buffers, uint64_t offset, const uint32_t *short_cb) {
#else
ArgumentEncodingContext::encodeConstantBuffers(const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT * constant_buffers, uint64_t offset) {
#endif
  if (unlikely(DrawCostTraceOn()))   /* aau-draw-cost-trace */
    DcCur(frame_id_, queue_).v[DcCBTable]++;
  uint64_t *encoded_buffer = getMappedArgumentBuffer<uint64_t, stage == PipelineStage::Compute>(offset);

  for (unsigned i = 0; i < reflection->NumConstantBuffers; i++) {
    auto &arg = constant_buffers[i];
    auto slot = 14 * unsigned(stage) + arg.SM50BindingSlot;
    switch (arg.Type) {
    case SM50BindingType::ConstantBuffer: {
      auto &cbuf = cbuf_[slot];
      if (!cbuf.buffer.ptr()) {
        encoded_buffer[arg.StructurePtrOffset] = dummy_cbuffer_info_.gpu_address;
        makeResident<stage, kind>(dummy_cbuffer_, GetResidencyMask<kind>(stage, true, false));
        continue;
      }
      auto argbuf = cbuf.buffer;
      auto valid_length = argbuf->length() > cbuf.offset ? argbuf->length() - cbuf.offset : 0;
      auto [argbuf_alloc, argbuf_offset] = access<stage>(argbuf, cbuf.offset, valid_length, ResourceAccess::Read);
      encoded_buffer[arg.StructurePtrOffset] = argbuf_alloc->gpuAddress() + argbuf_offset + cbuf.offset;
      makeResident<stage, kind>(argbuf.ptr());
#if defined(__i386__)  /* madeira-bcd: 32-bit (i386) builds only, as the fork shipped it */
      /* madeira-bcd: short constant buffers -- bind a zero-padded copy. D3D reads
       * past the end of a constant buffer as 0; Metal would read the next bytes. */
      if (short_cb && arg.SM50BindingSlot < 14 && short_cb[2 * arg.SM50BindingSlot]) {
        uint32_t pad_off = short_cb[2 * arg.SM50BindingSlot] - 1, pad_bytes = short_cb[2 * arg.SM50BindingSlot + 1];
        /* The CPU mapping is the buffer's storage on iOS (unified memory; a
         * GpuManaged buffer is CpuPlaced and Managed does not exist there). */
        auto src = (const char *)argbuf_alloc->mappedMemory(0);
        static unsigned madeira_cb_copied, madeira_cb_nomap;
        if (!src) {
          if (++madeira_cb_nomap <= 4 || (madeira_cb_nomap & 0xffff) == 0)
            WARN("[cb-short] madeira-cmp encode: no CPU mapping, copy skipped (#", madeira_cb_nomap, ")");
        } else if (++madeira_cb_copied <= 4 || (madeira_cb_copied & 0xfffff) == 0) {
          WARN("[cb-short] madeira-cmp encode: zero-padded copy bound (#", madeira_cb_copied, ", ", pad_bytes, " bytes)");
        }
        if (src) {
          char *dst = getMappedArgumentBuffer<char, stage == PipelineStage::Compute>(pad_off);
          size_t have = valid_length < pad_bytes ? valid_length : pad_bytes;
          memcpy(dst, src + argbuf_offset + cbuf.offset, have);
          memset(dst + have, 0, pad_bytes - have);
          encoded_buffer[arg.StructurePtrOffset] = getArgumentBufferGpuAddress<stage == PipelineStage::Compute>(
              getFinalArgumentBufferOffset<stage == PipelineStage::Compute>(pad_off));
        }
      }
#endif
      break;
    }
    default:
      DXMT_UNREACHABLE
    }
  }

  if constexpr (stage == PipelineStage::Compute) {
    auto &cmd = encodeComputeCommand<wmtcmd_compute_setbufferoffset>();
    cmd.type = WMTComputeCommandSetBufferOffset;
    cmd.offset = getFinalArgumentBufferOffset<true>(offset);
    cmd.index = SM50_BINDING_INDEX_CONSTANT_BUFFER;
  } else {
    auto &cmd = encodeRenderCommand<wmtcmd_render_setbufferoffset>();
    cmd.offset = getFinalArgumentBufferOffset(offset);
    cmd.index = SM50_BINDING_INDEX_CONSTANT_BUFFER;
    if constexpr (stage == PipelineStage::Vertex) {
      if constexpr (kind == PipelineKind::Geometry)
        cmd.type = WMTRenderCommandSetObjectBufferOffset;
      else if constexpr (kind == PipelineKind::Tessellation) {
        cmd.type = WMTRenderCommandSetObjectBufferOffset;
        cmd.index = SM50_BINDING_INDEX_CONSTANT_BUFFER2;
      } else
        cmd.type = WMTRenderCommandSetVertexBufferOffset;
    } else if constexpr (stage == PipelineStage::Pixel) {
      cmd.type = WMTRenderCommandSetFragmentBufferOffset;
    } else if constexpr (stage == PipelineStage::Hull) {
      cmd.type = WMTRenderCommandSetObjectBufferOffset;
    } else if constexpr (stage == PipelineStage::Domain) {
      cmd.type = WMTRenderCommandSetMeshBufferOffset;
    } else if constexpr (stage == PipelineStage::Geometry) {
      cmd.type = WMTRenderCommandSetMeshBufferOffset;
    } else {
      assert(0 && "Not implemented or unreachable");
    }
  }
};

template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Vertex, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Pixel, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Vertex, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Pixel, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Hull, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Domain, PipelineKind::Tessellation>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Compute, PipelineKind::Ordinary>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Vertex, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Geometry, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);
template void ArgumentEncodingContext::encodeShaderResources<PipelineStage::Pixel, PipelineKind::Geometry>(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t argument_buffer_offset
);

inline uint64_t
TextureMetadata(uint32_t array_length, float min_lod) {
  return ((uint64_t)array_length << 32) | (uint64_t)std::bit_cast<uint32_t>(min_lod);
}

template <PipelineStage stage, PipelineKind kind>
void
ArgumentEncodingContext::encodeShaderResources(
    const MTL_SHADER_REFLECTION *reflection, const MTL_SM50_SHADER_ARGUMENT *arguments, uint64_t offset
) {
  if (unlikely(DrawCostTraceOn()))   /* aau-draw-cost-trace */
    DcCur(frame_id_, queue_).v[DcSRVTable]++;
  auto BindingCount = reflection->NumArguments;
  uint64_t *encoded_buffer = getMappedArgumentBuffer<uint64_t, stage == PipelineStage::Compute>(offset);

  auto &UAVBindingSet = stage == PipelineStage::Compute ? cs_uav_ : om_uav_;

  for (unsigned i = 0; i < BindingCount; i++) {
    auto &arg = arguments[i];
    switch (arg.Type) {
    case SM50BindingType::ConstantBuffer: {
      DXMT_UNREACHABLE
    }
    case SM50BindingType::Sampler: {
      auto slot = 16 * unsigned(stage) + arg.SM50BindingSlot;
      auto &sampler = sampler_[slot].sampler;
      if (!sampler) {
        encoded_buffer[arg.StructurePtrOffset] = dummy_sampler_info_.gpu_resource_id;
        encoded_buffer[arg.StructurePtrOffset + 1] = dummy_sampler_info_.gpu_resource_id;
        encoded_buffer[arg.StructurePtrOffset + 2] = (uint64_t)std::bit_cast<uint32_t>(0.0f);
        break;
      }
      encoded_buffer[arg.StructurePtrOffset] = sampler->sampler_state_handle;
      encoded_buffer[arg.StructurePtrOffset + 1] = sampler->sampler_state_cube_handle;
      encoded_buffer[arg.StructurePtrOffset + 2] = (uint64_t)std::bit_cast<uint32_t>(sampler->lod_bias);
      break;
    }
    case SM50BindingType::SRV: {
      auto slot = 128 * unsigned(stage) + arg.SM50BindingSlot;
      auto &srv = resview_[slot];

      if (arg.Flags & MTL_SM50_SHADER_ARGUMENT_BUFFER) {
        if (srv.buffer.ptr()) {
          auto [srv_alloc, offset] = access<stage>(srv.buffer, srv.slice.byteOffset, srv.slice.byteLength, ResourceAccess::Read);
          encoded_buffer[arg.StructurePtrOffset] = srv_alloc->gpuAddress() + offset + srv.slice.byteOffset;
          encoded_buffer[arg.StructurePtrOffset + 1] = srv.slice.byteLength;
          makeResident<stage, kind>(srv.buffer.ptr());
        } else {
          encoded_buffer[arg.StructurePtrOffset] = 0;
          encoded_buffer[arg.StructurePtrOffset + 1] = 0;
        }
      } else if (arg.Flags & MTL_SM50_SHADER_ARGUMENT_TEXTURE) {
        if (srv.buffer.ptr()) {
          assert(arg.Flags & MTL_SM50_SHADER_ARGUMENT_TBUFFER_OFFSET);
          auto [view, offset] = access<stage>(srv.buffer, srv.viewId, ResourceAccess::Read);
          encoded_buffer[arg.StructurePtrOffset] = view.gpu_resource_id;
          encoded_buffer[arg.StructurePtrOffset + 1] =
              ((uint64_t)srv.slice.elementCount << 32) | (uint64_t)(srv.slice.firstElement + offset);
          makeResident<stage, kind>(srv.buffer.ptr(), srv.viewId);
        } else if (srv.texture.ptr()) {
          assert(arg.Flags & MTL_SM50_SHADER_ARGUMENT_TEXTURE_MINLOD_CLAMP);
          auto viewIdChecked = srv.texture->checkViewUseArray(srv.viewId, arg.Flags & MTL_SM50_SHADER_ARGUMENT_TEXTURE_ARRAY);
          encoded_buffer[arg.StructurePtrOffset] =
              access<stage>(srv.texture, viewIdChecked, ResourceAccess::Read).gpuResourceID;
          /* ml1252: never let the top sampled level be one a clamped copy left
           * empty -- step past it to the next populated level (one mip blurrier,
           * instead of black). The shader clamps in VIEW space, whose LOD 0 is
           * physical mip firstMiplevel. */
          float min_lod = 0.0f;
          if (uint32_t lost = srv.texture->lostLevels()) {   /* else it is always 0 */
            const uint32_t view_base = srv.texture->firstMiplevel(viewIdChecked);   /* physical */
            uint32_t lvl = view_base;
            while (lvl < 31 && ((lost >> lvl) & 1u) && (lvl + 1) < srv.texture->mipLevelCount())
              lvl++;
            min_lod = float(lvl - view_base);
          }
          encoded_buffer[arg.StructurePtrOffset + 1] = TextureMetadata(srv.texture->arrayLength(viewIdChecked), min_lod);
          makeResident<stage, kind>(srv.texture.ptr(), viewIdChecked);
        } else {
          encoded_buffer[arg.StructurePtrOffset] = 0;
          encoded_buffer[arg.StructurePtrOffset + 1] = 0;
        }
      }
      if (arg.Flags & MTL_SM50_SHADER_ARGUMENT_UAV_COUNTER) {
        assert(0 && "srv can not have counter associated");
      }
      break;
    }
    case SM50BindingType::UAV: {
      auto &uav = UAVBindingSet[arg.SM50BindingSlot];
      bool read = (arg.Flags >> 10) & 1, write = (arg.Flags >> 10) & 2;
      int access_flags =  ((arg.Flags >> 10) & 3) | ResourceAccess::UAV;

      if (arg.Flags & MTL_SM50_SHADER_ARGUMENT_BUFFER) {
        if (uav.buffer.ptr()) {
          auto [uav_alloc, offset] = access<stage>(uav.buffer, uav.slice.byteOffset, uav.slice.byteLength, access_flags);
          encoded_buffer[arg.StructurePtrOffset] = uav_alloc->gpuAddress() + offset + uav.slice.byteOffset;
          encoded_buffer[arg.StructurePtrOffset + 1] = uav.slice.byteLength;
          makeResident<stage, kind>(uav.buffer.ptr(), read, write);
        } else {
          encoded_buffer[arg.StructurePtrOffset] = 0;
          encoded_buffer[arg.StructurePtrOffset + 1] = 0;
        }
      } else if (arg.Flags & MTL_SM50_SHADER_ARGUMENT_TEXTURE) {
        if (uav.buffer.ptr()) {
          assert(arg.Flags & MTL_SM50_SHADER_ARGUMENT_TBUFFER_OFFSET);
          auto [view, offset] = access<stage>(uav.buffer, uav.viewId, access_flags);
          encoded_buffer[arg.StructurePtrOffset] = view.gpu_resource_id;
          encoded_buffer[arg.StructurePtrOffset + 1] =
              ((uint64_t)uav.slice.elementCount << 32) | (uint64_t)(uav.slice.firstElement + offset);
          makeResident<stage, kind>(uav.buffer.ptr(), uav.viewId, read, write);
        } else if (uav.texture.ptr()) {
          assert(arg.Flags & MTL_SM50_SHADER_ARGUMENT_TEXTURE_MINLOD_CLAMP);
          auto viewIdChecked = uav.texture->checkViewUseArray(uav.viewId, arg.Flags & MTL_SM50_SHADER_ARGUMENT_TEXTURE_ARRAY);
          encoded_buffer[arg.StructurePtrOffset] = access<stage>(uav.texture, viewIdChecked, access_flags).gpuResourceID;
          encoded_buffer[arg.StructurePtrOffset + 1] = TextureMetadata(uav.texture->arrayLength(viewIdChecked), 0);
          makeResident<stage, kind>(uav.texture.ptr(), viewIdChecked, read, write);
        } else {
          encoded_buffer[arg.StructurePtrOffset] = 0;
          encoded_buffer[arg.StructurePtrOffset + 1] = 0;
        }
      }
      if (arg.Flags & MTL_SM50_SHADER_ARGUMENT_UAV_COUNTER) {
        if (uav.counter) {
          auto [counter_alloc, offset] = access<stage>(uav.counter);
          encoded_buffer[arg.StructurePtrOffset + 2] = counter_alloc->gpuAddress() + offset;
          makeResident<stage, kind>(uav.counter.ptr());
        } else {
          /*
           * potentially cause gpu pagefault, even providing a dummy buffer doesn't improve since the returned
           * counter value is likely to be used as an index to another read/write operation.
           */
          encoded_buffer[arg.StructurePtrOffset + 2] = 0;
        }
      }
      break;
    }
    }
  }

  if constexpr (stage == PipelineStage::Compute) {
    auto &cmd = encodeComputeCommand<wmtcmd_compute_setbufferoffset>();
    cmd.type = WMTComputeCommandSetBufferOffset;
    cmd.offset = getFinalArgumentBufferOffset<true>(offset);
    cmd.index = SM50_BINDING_INDEX_ARGUMENT_TABLE;
  } else {
    auto &cmd = encodeRenderCommand<wmtcmd_render_setbufferoffset>();
    cmd.offset = getFinalArgumentBufferOffset(offset);
    cmd.index = SM50_BINDING_INDEX_ARGUMENT_TABLE;
    if constexpr (stage == PipelineStage::Vertex) {
      if constexpr (kind == PipelineKind::Geometry)
        cmd.type = WMTRenderCommandSetObjectBufferOffset;
      else if constexpr (kind == PipelineKind::Tessellation) {
        cmd.type = WMTRenderCommandSetObjectBufferOffset;
        cmd.index = SM50_BINDING_INDEX_ARGUMENT_TABLE2;
      } else
        cmd.type = WMTRenderCommandSetVertexBufferOffset;
    } else if constexpr (stage == PipelineStage::Pixel) {
      cmd.type = WMTRenderCommandSetFragmentBufferOffset;
    } else if constexpr (stage == PipelineStage::Hull) {
      cmd.type = WMTRenderCommandSetObjectBufferOffset;
    } else if constexpr (stage == PipelineStage::Domain) {
      cmd.type = WMTRenderCommandSetMeshBufferOffset;
    } else if constexpr (stage == PipelineStage::Geometry) {
      cmd.type = WMTRenderCommandSetMeshBufferOffset;
    } else {
      assert(0 && "Not implemented or unreachable");
    }
  }
}

CounterAllocation *
ArgumentEncodingContext::getCounterAllocation(Rc<Counter> const &counter) {
  return queue_.counter_pool.getCurrentAllocation(counter);
}

void
ArgumentEncodingContext::retainAllocation(Allocation* allocation) {
  if (allocation->checkRetained(seq_id_))
    return;
  queue_.Retain(seq_id_, allocation);
}

void
ArgumentEncodingContext::clearColor(Rc<Texture> &&texture, uint64_t viewId, unsigned arrayLength, WMTClearColor color) {
  assert(!encoder_current);
  auto encoder_info = allocate<ClearEncoderData>();
  encoder_info->type = EncoderType::Clear;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->clear_dsv = 0;
  encoder_info->color = color;
  SanitizeRTVClearColor(texture->pixelFormat(viewId), encoder_info->color);
  encoder_info->array_length = arrayLength;
  encoder_info->width = texture->width(viewId);
  encoder_info->height = texture->height(viewId);
  encoder_current = encoder_info;

  encoder_info->attachment = access(texture, viewId, ResourceAccess::Write);

  currentFrameStatistics().clear_pass_count++;

  endPass();
}

void
ArgumentEncodingContext::clearDepthStencil(
    Rc<Texture> &&texture, uint64_t viewId, unsigned arrayLength, unsigned flag, float depth, uint8_t stencil
) {
  assert(!encoder_current);
  auto encoder_info = allocate<ClearEncoderData>();
  encoder_info->type = EncoderType::Clear;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->clear_dsv = flag & DepthStencilPlanarFlags(texture->pixelFormat());
  encoder_info->depth_stencil = {depth, stencil};
  encoder_info->array_length = arrayLength;
  encoder_info->width = texture->width(viewId);
  encoder_info->height = texture->height(viewId);
  encoder_current = encoder_info;

  encoder_info->attachment = access(texture, viewId, ResourceAccess::Write);

  currentFrameStatistics().clear_pass_count++;
  
  endPass();
}

void
ArgumentEncodingContext::resolveTexture(
    Rc<Texture> &&src, TextureViewKey src_view, Rc<Texture> &&dst, TextureViewKey dst_view,
    WMT::RenderPipelineState pso, std::optional<WMTScissorRect> src_rect, WMTOrigin dst_origin,
    WMTSize resolve_size
) {
  assert(!encoder_current);
  auto encoder_info = allocate<ResolveEncoderData>();
  encoder_info->type = EncoderType::Resolve;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_current = encoder_info;

  encoder_info->src = access(src, src_view, ResourceAccess::Read);
  encoder_info->dst = access(dst, dst_view, ResourceAccess::Write);
  encoder_info->pso = pso;
  encoder_info->src_rect = src_rect;
  encoder_info->dst_origin = dst_origin;
  encoder_info->resolve_size = resolve_size;

  endPass();
};

/* MADEIRA (WOW64_DESIGN.md section 7.11): the three encoder entry points the
 * Direct3D 9 frontend needs, imported from the upstream v0.4-d3d9 tag (see
 * LICENSE-MADEIRA.md). d3d11 calls none of them. */

void
ArgumentEncodingContext::resolveDepthTexture(
    Rc<Texture> &&src, TextureViewKey src_view, Rc<Texture> &&dst, TextureViewKey dst_view,
    WMT::RenderPipelineState pso, std::optional<WMTScissorRect> src_rect, WMTOrigin dst_origin, WMTSize resolve_size
) {
  assert(!encoder_current);
  auto encoder_info = allocate<ResolveEncoderData>();
  encoder_info->type = EncoderType::Resolve;
  encoder_info->id = nextEncoderId();
  encoder_current = encoder_info;

  encoder_info->src = access(src, src_view, ResourceAccess::Read);
  encoder_info->dst = access(dst, dst_view, ResourceAccess::Write);
  encoder_info->pso = pso;
  encoder_info->src_rect = src_rect;
  encoder_info->dst_origin = dst_origin;
  encoder_info->resolve_size = resolve_size;
  encoder_info->is_depth = true;

  endPass();
};

void
ArgumentEncodingContext::stretchBlit(
    Rc<Texture> &&src, TextureViewKey src_view, Rc<Texture> &&dst, TextureViewKey dst_view,
    WMT::RenderPipelineState pso, WMT::SamplerState sampler, WMTOrigin src_origin, WMTSize src_size,
    WMTOrigin dst_origin, WMTSize dst_size
) {
  assert(!encoder_current);
  // The src texture-view's level dimensions normalize the sample sub-rect into
  // uv-space. Texture::width/height(view) returns max(info_.width >>
  // firstMiplevel, 1), so a divide-by-zero is impossible.
  uint32_t src_view_w = src.ptr() ? src->width(src_view) : 1;
  uint32_t src_view_h = src.ptr() ? src->height(src_view) : 1;

  auto encoder_info = allocate<StretchBlitEncoderData>();
  encoder_info->type = EncoderType::StretchBlit;
  encoder_info->id = nextEncoderId();
  encoder_current = encoder_info;

  encoder_info->src = access(src, src_view, ResourceAccess::Read);
  encoder_info->dst = access(dst, dst_view, ResourceAccess::Write);
  encoder_info->pso = pso;
  encoder_info->sampler = sampler;
  encoder_info->src_uv_origin[0] = float(src_origin.x) / float(src_view_w);
  encoder_info->src_uv_origin[1] = float(src_origin.y) / float(src_view_h);
  encoder_info->src_uv_size[0] = float(src_size.width) / float(src_view_w);
  encoder_info->src_uv_size[1] = float(src_size.height) / float(src_view_h);
  encoder_info->dst_origin = dst_origin;
  encoder_info->dst_size = dst_size;

  endPass();
}

void
ArgumentEncodingContext::copyTexture(
    const Rc<Texture> &src, unsigned src_level, unsigned src_slice, WMTOrigin src_origin, const Rc<Texture> &dst,
    unsigned dst_level, unsigned dst_slice, WMTOrigin dst_origin, WMTSize size
) {
  assert(!encoder_current);
  startBlitPass();
  auto src_tex = access(src, src_level, src_slice, ResourceAccess::Read);
  auto dst_tex = access(dst, dst_level, dst_slice, ResourceAccess::Write);
  auto &cmd = encodeBlitCommand<wmtcmd_blit_copy_from_texture_to_texture>();
  cmd.type = WMTBlitCommandCopyFromTextureToTexture;
  cmd.src = src_tex.handle;
  cmd.src_slice = src_slice;
  cmd.src_level = src_level;
  cmd.src_origin = src_origin;
  cmd.src_size = size;
  cmd.dst = dst_tex.handle;
  cmd.dst_slice = dst_slice;
  cmd.dst_level = dst_level;
  cmd.dst_origin = dst_origin;
  endPass();
}

void
ArgumentEncodingContext::optimizeTextureForGPUAccess(const Rc<Texture> &texture, unsigned level, unsigned slice) {
  assert(!encoder_current);
  // Write access: the re-tile mutates the texture's layout, so it must register
  // as the subresource's last writer for the following sample to wait on it.
  startBlitPass();
  auto tex = access(texture, level, slice, ResourceAccess::Write);
  auto &cmd = encodeBlitCommand<wmtcmd_blit_optimize_contents>();
  cmd.type = WMTBlitCommandOptimizeContentsForGPUAccess;
  cmd.texture = tex.handle;
  cmd.slice = slice;
  cmd.level = level;
  endPass();
}

void
ArgumentEncodingContext::present(Rc<Texture> &texture, Rc<Presenter> &presenter, double after, DXMTPresentMetadata metadata) {
  assert(!encoder_current);
  auto encoder_info = allocate<PresentData>();
  encoder_info->type = EncoderType::Present;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->presenter = presenter;
  encoder_info->after = after;
  encoder_info->metadata = metadata;

  encoder_current = encoder_info;
  encoder_info->backbuffer = access(texture, texture->fullView, ResourceAccess::Read).texture;
  endPass();
}

void
ArgumentEncodingContext::upscale(Rc<Texture> &texture, Rc<Texture> &upscaled, Rc<SpatialScaler> &scaler) {
  assert(!encoder_current);
  auto encoder_info = allocate<SpatialUpscaleData>();
  encoder_info->type = EncoderType::SpatialUpscale;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->scaler = scaler;

  encoder_current = encoder_info;
  encoder_info->backbuffer = access(texture, texture->fullView, ResourceAccess::Read).texture;
  encoder_info->upscaled = access(upscaled, upscaled->fullView, ResourceAccess::Write).texture;
  endPass();
}

void
ArgumentEncodingContext::upscaleTemporal(
    Rc<Texture> &input, Rc<Texture> &output, Rc<Texture> &depth, Rc<Texture> &motion_vector, TextureViewKey mvViewId,
    Rc<Texture> &exposure, Rc<TemporalScaler> &scaler, const WMTFXTemporalScalerProps &props
) {
  assert(!encoder_current);
  auto encoder_info = allocate<TemporalUpscaleData>();
  encoder_info->type = EncoderType::TemporalUpscale;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->scaler = scaler;
  encoder_info->props = props;

  encoder_current = encoder_info;
  encoder_info->input = access(input, input->fullView, ResourceAccess::Read).texture;
  encoder_info->depth = access(depth, depth->fullView, ResourceAccess::Read).texture;
  encoder_info->motion_vector = access(motion_vector, mvViewId, ResourceAccess::Read).texture;
  encoder_info->output = access(output, output->fullView, ResourceAccess::Write).texture;
  if (exposure) {
    encoder_info->exposure = access(exposure, exposure->fullView, ResourceAccess::Read).texture;
  }
  endPass();
}

void
ArgumentEncodingContext::signalEvent(uint64_t value) {
  assert(!encoder_current);
  auto encoder_info = allocate<SignalEventData>();
  encoder_info->type = EncoderType::SignalEvent;
  encoder_info->id = ~0ull;
  encoder_info->event = queue_.event;
  encoder_info->value = value;

  encoder_current = encoder_info;
  endPass();
}

void
ArgumentEncodingContext::signalEvent(WMT::Reference<WMT::Event> &&event, uint64_t value) {
  assert(!encoder_current);
  auto encoder_info = allocate<SignalEventData>();
  encoder_info->type = EncoderType::SignalEvent;
  encoder_info->id = ~0ull;
  encoder_info->event = std::move(event);
  encoder_info->value = value;

  encoder_current = encoder_info;
  endPass();
}

void
ArgumentEncodingContext::signalEventByHandle(obj_handle_t event_handle, uint64_t value) {
  assert(!encoder_current);
  auto encoder_info = allocate<SignalEventData>();
  encoder_info->type = EncoderType::SignalEvent;
  encoder_info->id = nextEncoderId();
  // Reference operator=(Class non_retained); retains, paired with the
  // SignalEventData destructor's release. The retain runs on the encode
  // thread so the calling-thread emit site dodges a wine_unix_call.
  encoder_info->event = WMT::Event{event_handle};
  encoder_info->value = value;

  encoder_current = encoder_info;
  endPass();
}

void
ArgumentEncodingContext::waitEvent(WMT::Reference<WMT::Event> &&event, uint64_t value) {
  assert(!encoder_current);
  auto encoder_info = allocate<WaitForEventData>();
  encoder_info->type = EncoderType::WaitForEvent;
  encoder_info->id = ~0ull;
  encoder_info->event = std::move(event);
  encoder_info->value = value;

  encoder_current = encoder_info;
  endPass();
}

RenderEncoderData *
ArgumentEncodingContext::startRenderPass(
    uint8_t dsv_planar_flags, uint8_t dsv_readonly_flags, uint8_t render_target_count, uint64_t encoder_argbuf_size
) {
  assert(!encoder_current);
  auto encoder_info = allocate<RenderEncoderData>();
  encoder_info->type = EncoderType::Render;
  encoder_info->encoder_id_vertex = nextEncoderId();
  encoder_info->fence_wait_vertex = {};
  encoder_info->fence_update_vertex = {encoder_info->encoder_id_vertex};
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->cmd_head.type = WMTRenderCommandNop;
  encoder_info->cmd_head.next.set(0);
  encoder_info->cmd_tail = (wmtcmd_base *)&encoder_info->cmd_head;
  encoder_info->dsv_planar_flags = dsv_planar_flags;
  encoder_info->dsv_readonly_flags = dsv_readonly_flags;
  encoder_info->render_target_count = render_target_count;
#if defined(__i386__)  /* madeira-bcd: 32-bit (i386) builds only, as the fork shipped it */
  auto [gpu_buffer_contents, gpu_buffer_, offset, gpu_address_] = queue_.AllocateArgumentBufferGpu(seq_id_, encoder_argbuf_size);
  encoder_info->allocated_argbuf_gpu_address = gpu_address_;
#else
  auto [gpu_buffer_contents, gpu_buffer_, offset] = queue_.AllocateArgumentBuffer(seq_id_, encoder_argbuf_size);
#endif
  encoder_info->allocated_argbuf = gpu_buffer_;
  encoder_info->allocated_argbuf_offset = offset;
  encoder_info->allocated_argbuf_mapping = gpu_buffer_contents;
  encoder_current = encoder_info;

  currentFrameStatistics().render_pass_count++;
  if (unlikely(DrawCostTraceOn()))   /* aau-draw-cost-trace */
    DcCur(frame_id_, queue_).v[DcArgbufBytes] += encoder_argbuf_size;

  vro_state_.beginEncoder();

  return encoder_info;
}

EncoderData *
ArgumentEncodingContext::startComputePass(uint64_t encoder_argbuf_size) {
  assert(!encoder_current);
  auto encoder_info = allocate<ComputeEncoderData>();
  encoder_info->type = EncoderType::Compute;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->cmd_head.type = WMTComputeCommandNop;
  encoder_info->cmd_head.next.set(0);
  encoder_info->cmd_tail = (wmtcmd_base *)&encoder_info->cmd_head;
#if defined(__i386__)  /* madeira-bcd: 32-bit (i386) builds only, as the fork shipped it */
  auto [gpu_buffer_contents, gpu_buffer_, offset, gpu_address_] = queue_.AllocateArgumentBufferGpu(seq_id_, encoder_argbuf_size);
  encoder_info->allocated_argbuf_gpu_address = gpu_address_;
#else
  auto [gpu_buffer_contents, gpu_buffer_, offset] = queue_.AllocateArgumentBuffer(seq_id_, encoder_argbuf_size);
#endif
  encoder_info->allocated_argbuf = gpu_buffer_;
  encoder_info->allocated_argbuf_offset = offset;
  encoder_info->allocated_argbuf_mapping = gpu_buffer_contents;
  encoder_current = encoder_info;

  currentFrameStatistics().compute_pass_count++;
  if (unlikely(DrawCostTraceOn()))   /* aau-draw-cost-trace */
    DcCur(frame_id_, queue_).v[DcArgbufBytes] += encoder_argbuf_size;

  return encoder_info;
}

EncoderData *
ArgumentEncodingContext::startBlitPass() {
  assert(!encoder_current);
  auto encoder_info = allocate<BlitEncoderData>();
  encoder_info->type = EncoderType::Blit;
  encoder_info->id = nextEncoderId();
  encoder_info->fence_wait = {};
  encoder_info->fence_update = {encoder_info->id};
  encoder_info->cmd_head.type = WMTBlitCommandNop;
  encoder_info->cmd_head.next.set(0);
  encoder_info->cmd_tail = (wmtcmd_base *)&encoder_info->cmd_head;
  encoder_current = encoder_info;

  currentFrameStatistics().blit_pass_count++;

  return encoder_info;
}

void
ArgumentEncodingContext::endPass() {
  assert(encoder_current);
  encoder_last->next = encoder_current;
  encoder_last = encoder_current;

  if (encoder_current->id != ~0ull) {
    if (encoder_current->type == EncoderType::Render) {
      vro_state_.endEncoder();
      auto render_encoder = static_cast<RenderEncoderData *>(encoder_current);

      if (render_encoder->depth.attachment && !(render_encoder->dsv_readonly_flags & 1))
        access<PipelineStage::Pixel>(
            render_encoder->depth.attachment->allocation->descriptor, render_encoder->depth.attachment->key,
            ResourceAccess::Write
        );
      if (render_encoder->stencil.attachment && !(render_encoder->dsv_readonly_flags & 2))
        access<PipelineStage::Pixel>(
            render_encoder->stencil.attachment->allocation->descriptor, render_encoder->stencil.attachment->key,
            ResourceAccess::Write
        );

      render_encoder->fence_wait_vertex =
          fence_locality_.collectAndSimplifyWaits(render_encoder->fence_wait_vertex, render_encoder->encoder_id_vertex);
      encoder_current->fence_wait =
          fence_locality_.collectAndSimplifyWaits(encoder_current->fence_wait, encoder_last->id, true);
    } else {
      encoder_current->fence_wait =
          fence_locality_.collectAndSimplifyWaits(encoder_current->fence_wait, encoder_last->id);
    }
  }

  encoder_current = nullptr;
  encoder_count_++;
}

std::pair<WMT::Buffer, size_t>
ArgumentEncodingContext::allocateTempBuffer(size_t size, size_t alignment) {
  return queue_.AllocateTempBuffer(seq_id_, size, alignment);
};

AllocatedTempBufferSlice
ArgumentEncodingContext::allocateTempBuffer1(size_t size, size_t alignment) {
  return queue_.AllocateTempBuffer1(seq_id_, size, alignment);
};

void
ArgumentEncodingContext::beginVisibilityResultQuery(Rc<VisibilityResultQuery> &&query) {
  query->begin(seq_id_, vro_state_.getNextReadOffset());
  active_visibility_query_count_++;
  pending_queries_.push_back(std::move(query));
}
void
ArgumentEncodingContext::endVisibilityResultQuery(Rc<VisibilityResultQuery> &&query) {
  query->end(seq_id_, vro_state_.getNextReadOffset());
  assert(active_visibility_query_count_);
  active_visibility_query_count_--;
}
void
ArgumentEncodingContext::bumpVisibilityResultOffset() {
  auto render_encoder = currentRenderEncoder();
  render_encoder->use_visibility_result = render_encoder->use_visibility_result || bool(active_visibility_query_count_);

  uint64_t offset;
  if (vro_state_.tryGetNextWriteOffset(active_visibility_query_count_, offset)) {
    auto &cmd = encodeRenderCommand<wmtcmd_render_setvisibilitymode>();
    cmd.type = WMTRenderCommandSetVisibilityMode;
    if (~offset == 0) {
      cmd.mode = WMTVisibilityResultModeDisabled;
      cmd.offset = 0;
    } else {
      cmd.mode = WMTVisibilityResultModeCounting;
      cmd.offset = offset << 3;
    }
  }
}

FrameStatistics&
ArgumentEncodingContext::currentFrameStatistics() {
  return queue_.statistics.at(frame_id_);
}

void
ArgumentEncodingContext::sampleTimestamp(Rc<TimestampQuery> &&query) {
  assert(!encoder_current);
  if (encoder_last && encoder_last->type == EncoderType::SampleTimestamp) {
    timestamp_state_.coalesceQuery(query.ptr());
    static_cast<SampleTimestampData *>(encoder_last)->queries.push_back(std::move(query));
    return;
  }
  auto encoder_info = allocate<SampleTimestampData>();
  encoder_info->type = EncoderType::SampleTimestamp;
  encoder_info->id = ~0ull;
  encoder_info->readback_index = timestamp_state_.addQuery(query.ptr());
  encoder_info->queries = {};
  encoder_info->queries.push_back(std::move(query));

  encoder_current = encoder_info;
  endPass();
}

void
ArgumentEncodingContext::resolveComputePassBarrier() {
  assert(encoder_current);
  assert(encoder_current->type == EncoderType::Compute);
  auto &barrier_state = encoder_current->barrier_state;
  if (barrier_state.barrierSet & ~intrapass_barrier_control_bits_) {
    auto &cmd = encodeComputeCommand<wmtcmd_compute_memory_barrier>();
    cmd.type = WMTComputeCommandMemoryBarrier;
    cmd.scope = WMTBarrierScopeBuffers | WMTBarrierScopeTextures;
    barrier_state.barrierSet = 0;
  }
}

void
ArgumentEncodingContext::resolveRenderPassBarrier() {
  assert(encoder_current);
  assert(encoder_current->type == EncoderType::Render);
  auto &barrier_state = encoder_current->barrier_state;
  if (barrier_state.barrierPreRasterAfterFragmentSet & ~intrapass_barrier_control_bits_) {
    // TODO(barrier): encoder split
    WARN("A fragment-vertex barrier is omitted");
    barrier_state.barrierSet = 0;
    barrier_state.barrierPreRasterSet = 0;
    barrier_state.barrierFragmentAfterPreRasterSet = 0;
    barrier_state.barrierPreRasterAfterFragmentSet = 0;
    return;
  }
  // Individual barriers
  if (barrier_state.barrierSet & ~intrapass_barrier_control_bits_) {
    tile_barrier_cmd.dispatch();
    barrier_state.barrierSet = 0;
  }
  if (barrier_state.barrierPreRasterSet & ~intrapass_barrier_control_bits_) {
    auto &cmd = encodeRenderCommand<wmtcmd_render_memory_barrier>();
    cmd.type = WMTRenderCommandMemoryBarrier;
    cmd.scope = WMTBarrierScopeBuffers | WMTBarrierScopeTextures;
    cmd.stages_before = WMTRenderStagePreRaster;
    cmd.stages_after = WMTRenderStagePreRaster;
    barrier_state.barrierPreRasterSet = 0;
  }
  if (barrier_state.barrierFragmentAfterPreRasterSet & ~intrapass_barrier_control_bits_) {
    auto &cmd = encodeRenderCommand<wmtcmd_render_memory_barrier>();
    cmd.type = WMTRenderCommandMemoryBarrier;
    cmd.scope = WMTBarrierScopeBuffers | WMTBarrierScopeTextures;
    cmd.stages_before = WMTRenderStageFragment;
    cmd.stages_after = WMTRenderStagePreRaster;
    barrier_state.barrierFragmentAfterPreRasterSet = 0;
  }
}

void
ArgumentEncodingContext::$$setEncodingContext(uint64_t seq_id, uint64_t frame_id) {
  current_buffer_chunk_ = 0;
  cpu_buffer_ = cpu_buffer_chunks_[current_buffer_chunk_].ptr;
  cpu_buffer_offset_ = 0;
  seq_id_ = seq_id;
  frame_id_ = frame_id;
}

constexpr unsigned kEncoderOptimizerThreshold = 64;

static bool
settleEmptyQueries() {
  static const bool enabled = madeiraSwitch("DXMT_QUERY_SETTLE_EMPTY");
  return enabled;
}

QueryReadbacks
ArgumentEncodingContext::flushCommands(WMT::CommandBuffer cmdbuf, uint64_t seqId, uint64_t event_seq_id) {
  assert(!encoder_current);

  /* iOS-Madeira 2026-07-03: drain autoreleased thunk objects once per flush.
   * Everything created through the winemetal unix thunks in this function —
   * render/compute/blit encoders, and critically the CAMetalDrawable from
   * Presenter::encodeCommands — is returned autoreleased onto a Wine pthread
   * that never drains a pool, so on iOS the drawables accumulated forever.
   * After maximumDrawableCount (3) leaked drawables, every nextDrawable
   * blocks its full 1s timeout: the intermittent "present counter climbs at
   * ~1 FPS but the screen stays black" failure. The command buffer retains
   * the drawable through presentation, so draining here is safe. */
  auto pool = WMT::MakeAutoreleasePool();

  unsigned encoder_count = encoder_count_;
  unsigned encoder_index = 0;
  EncoderData **encoders =
      reinterpret_cast<EncoderData **>(allocate_cpu_heap(sizeof(EncoderData *) * encoder_count, alignof(EncoderData *))
      );

  {
    EncoderData *current = encoder_head.next;
    while (current) {
      encoders[encoder_index++] = current;
      current = current->next;
    }
    assert(encoder_index == encoder_count);
  }

  if (encoder_count > 1) {
    unsigned j, i;
    for (j = encoder_count - 2; j != ~0u; j--) {
      // TODO(fences): we don't actively move encoders other than clear and render
      if (encoders[j]->type != EncoderType::Clear && encoders[j]->type != EncoderType::Render)
        continue;
      for (i = j + 1; i < encoder_count; i++) {
        if (encoders[i]->type == EncoderType::Null)
          continue;
        if (checkEncoderRelation(encoders[j], encoders[i]) == DXMT_ENCODER_LIST_OP_SYNCHRONIZE)
          break;
      }
    }
  }

  /* pass-merge-compute-1: after the render/clear optimizer, so the list is in
   * its final order; off unless MADEIRA_PASS_MERGE_COMPUTE=1. */
  if (encoder_count > 1 && MadeiraPassMergeComputeOn())
    madeiraMergeAdjacentCompute(encoders, encoder_count);

  if (unlikely(DrawCostTraceOn())) {   /* aau-draw-cost-trace: census after encoder merging */
    DcFrame &f = DcCur(frame_id_, queue_);
    f.v[DcFlush]++;
    for (unsigned k = 0; k < encoder_count; k++)
      DcCountEncoder(f, encoders[k]);
  }

  if (unlikely(MadeiraComputePassTraceOn()))   /* aau-compute-pass-trace: after all merging */
    CptCensus(encoders, encoder_count);

  QueryReadbacks readbacks{};

  if (auto count = vro_state_.reset()) {
    readbacks.visibility = std::make_unique<VisibilityResultReadback>(
        device_, seqId, count, pending_queries_
    );
  } else if (settleEmptyQueries() &&
             std::any_of(pending_queries_.begin(), pending_queries_.end(),
                         [=](auto &query) { return query->queryEndAt() == seqId; })) {
    /* MADEIRA (ml998): A QUERY THAT ENDS IN AN EMPTY SUBMISSION WAS LOST.
     *
     * VisibilityResultQuery only reports a value once seq_id_issued reaches
     * seq_id_end, and the only thing that advances seq_id_issued is
     * ~VisibilityResultReadback. When vro_state_.reset() returns 0 -- this
     * submission counted no visibility samples, e.g. a flush with no render
     * encoder -- no readback object was built, so nothing would ever issue
     * for seqId. The erase_if below then dropped every query whose END landed
     * here out of pending_queries_, and a query that BEGAN in an earlier
     * submission and ended in this empty one could never complete: a caller
     * polling GetData waited forever.
     *
     * The fix is an empty readback: no buffer, and a destructor that calls
     * issueEmpty() for the captured queries. It lives on this submission's
     * chunk exactly like a real one, so the finish thread destroys it in
     * submission order -- after the readback of every earlier submission,
     * whose samples the query still has to add. Settling the query here, on
     * the encode thread, would publish it as complete while those earlier
     * readbacks were still outstanding (an early, wrong result) and would race
     * the finish thread's issue() on the same query.
     *
     * DXMT_QUERY_SETTLE_EMPTY is a Madeira switch (util_madeira_switch.hpp):
     * on by default only in the i386 build. */
    readbacks.visibility = std::make_unique<VisibilityResultReadback>(device_, seqId, 0, pending_queries_);
  }
  std::erase_if(pending_queries_, [=](auto &query) -> bool { return query->queryEndAt() == seqId; });

  readbacks.timestamp = timestamp_state_.flush(cmdbuf);

  while (encoder_index) {
    auto current = encoders[encoder_count - encoder_index];
    switch (current->type) {
    case EncoderType::Render: {
      auto data = static_cast<RenderEncoderData *>(current);
      WMTRenderPassInfo render_pass_info;
      WMT::InitializeRenderPassInfo(render_pass_info);
      {
        for (unsigned i = 0; i < std::size(render_pass_info.colors); i++) {
          auto &color_data = data->colors[i];
          if (!color_data.attachment)
            continue;
          auto &color_info = render_pass_info.colors[i];
          color_info.texture = color_data.attachment.texture();
          color_info.load_action = color_data.load_action;
          color_info.store_action = color_data.store_action;
          color_info.level = color_data.level;
          color_info.slice = color_data.slice;
          color_info.depth_plane = color_data.depth_plane;
          color_info.clear_color = color_data.clear_color;
          color_info.resolve_texture = color_data.resolve_attachment.texture();
          color_info.resolve_level = color_data.resolve_level;
          color_info.resolve_slice = color_data.resolve_slice;
          color_info.resolve_depth_plane = color_data.resolve_depth_plane;
        }
        if (data->depth.attachment) {
          auto &depth_info = render_pass_info.depth;
          auto &depth_data = data->depth;
          depth_info.texture = depth_data.attachment.texture();
          depth_info.load_action = depth_data.load_action;
          depth_info.store_action = depth_data.store_action;
          depth_info.level = depth_data.level;
          depth_info.slice = depth_data.slice;
          depth_info.depth_plane = depth_data.depth_plane;
          depth_info.clear_depth = depth_data.clear_depth;
        }
        if (data->stencil.attachment) {
          auto &stencil_info = render_pass_info.stencil;
          auto &stencil_data = data->stencil;
          stencil_info.texture = stencil_data.attachment.texture();
          stencil_info.load_action = stencil_data.load_action;
          stencil_info.store_action = stencil_data.store_action;
          stencil_info.level = stencil_data.level;
          stencil_info.slice = stencil_data.slice;
          stencil_info.depth_plane = stencil_data.depth_plane;
          stencil_info.clear_stencil = stencil_data.clear_stencil;
        }
        render_pass_info.default_raster_sample_count = data->default_raster_sample_count;
        render_pass_info.render_target_array_length = data->render_target_array_length;
        render_pass_info.render_target_width = data->render_target_width;
        render_pass_info.render_target_height = data->render_target_height;
      }
      if (data->use_visibility_result) {
        assert(readbacks.visibility);
        render_pass_info.visibility_buffer = readbacks.visibility->visibility_result_heap;
      }
      auto gpu_buffer_ = data->allocated_argbuf;
      auto encoder = cmdbuf.renderCommandEncoder(render_pass_info);
      data->fence_wait.forEach(
          data->fence_wait_vertex, // if a fence is waited pre-raster, no need to wait again at fragment
          [&](auto id) { encoder.waitForFence(fence_pool_[id], WMTRenderStagePreRaster); },
          [&](auto id) { encoder.waitForFence(fence_pool_[id], WMTRenderStageFragment); }
      );
      encoder.setVertexBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_VERTEX_BUFFER);
      encoder.setVertexBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_CONSTANT_BUFFER);
      encoder.setVertexBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_ARGUMENT_TABLE);
      if (data->use_emulated_so)
        encoder.setVertexBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_STREAM_OUTPUT0);
      encoder.setFragmentBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_CONSTANT_BUFFER);
      encoder.setFragmentBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_ARGUMENT_TABLE);
      /* ml754: SKIP MESH BINDINGS WHEN THE DEVICE HAS NO MESH TRANSPORT.
       *
       * setObjectBuffer/setMeshBuffer are how DXMT feeds its object/mesh
       * lowering of D3D11 geometry shaders and tessellation. Apple's
       * PARAVIRTUAL Metal device implements none of it -- no mesh PSO creation,
       * no mesh encoder methods, no APV command packets -- so this line reaches
       * Metal's abstract selector and raises NSInvalidArgumentException, which
       * nobody catches and libc++abi turns into a process abort. That is what
       * killed a UE4 title on the research VM after it had already loaded
       * assets and gone to a black screen.
       *
       * ⚠️ respondsToSelector: answers YES here -- Metal DECLARES the selector
       * even though the paravirtual class does not implement it -- so runtime
       * probing cannot gate this. Opt in explicitly with
       * d3d11.noMeshShaders=1 instead, which leaves every real device
       * untouched.
       *
       * Skipping the BINDINGS stops the abort; the draw itself will render
       * nothing useful, which is the point -- it tells us whether the affected
       * draws even matter for reaching a menu before anyone invests in the
       * compute fallback. */
      static const int no_mesh =
          Config::getInstance().getOption<int>("d3d11.noMeshShaders", 0);
      if (no_mesh && (data->use_geometry || data->use_tessellation)) {
        static std::atomic<uint32_t> skipped{0};
        uint32_t n = skipped.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n == 1 || (n & 0x3FF) == 0)
          ERR("[mesh-skip] ml754 suppressed ", n, " mesh-bound draw setups (",
              data->use_tessellation ? "tessellation" : "geometry", ")");
      } else if (data->use_geometry || data->use_tessellation) {
        encoder.setObjectBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_VERTEX_BUFFER);
        encoder.setObjectBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_DRAW_ARGUMENTS);
        if (data->use_tessellation) {
          encoder.setObjectBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_CONSTANT_BUFFER2);
          encoder.setObjectBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_ARGUMENT_TABLE2);
        }
        encoder.setObjectBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_CONSTANT_BUFFER);
        encoder.setObjectBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_ARGUMENT_TABLE);
        encoder.setMeshBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_CONSTANT_BUFFER);
        encoder.setMeshBuffer(gpu_buffer_, 0, SM50_BINDING_INDEX_ARGUMENT_TABLE);
      }
      if (data->gs_arg_marshal_tasks.size()) {
        auto task_count = data->gs_arg_marshal_tasks.size();
        struct GS_MARSHAL_TASK {
          uint64_t draw_args;
          uint64_t dispatch_args_out;
          uint64_t max_object_threadgroups;
          uint32_t vertex_count_per_warp;
          uint32_t end_of_command;
        };
        auto [mapped_task_data, task_data_buffer, task_data_buffer_offset] =
            queue_.AllocateArgumentBuffer(seq_id_, sizeof(GS_MARSHAL_TASK) * task_count);
        auto tasks_data = (GS_MARSHAL_TASK *)mapped_task_data;
        for (unsigned i = 0; i<task_count; i++) {
          auto & task = data->gs_arg_marshal_tasks[i];
          tasks_data[i].draw_args = task.draw_arguments_va;
          tasks_data[i].dispatch_args_out = task.dispatch_arguments_va;
          tasks_data[i].max_object_threadgroups = task.max_object_threadgroups;
          tasks_data[i].vertex_count_per_warp = task.vertex_count_per_warp;
          tasks_data[i].end_of_command = 0;
          encoder.useResource(task.draw_arguments, WMTResourceUsageRead, WMTRenderStageVertex);
          encoder.useResource(task.dispatch_arguments_buffer, WMTResourceUsageWrite, WMTRenderStageVertex);
        }
        tasks_data[task_count - 1].end_of_command = 1;
        emulated_cmd.MarshalGSDispatchArguments(encoder, task_data_buffer, task_data_buffer_offset);
      }
      if (data->ts_arg_marshal_tasks.size()) {
        auto task_count = data->ts_arg_marshal_tasks.size();
        struct TS_MARSHAL_TASK {
          uint64_t draw_args;
          uint64_t dispatch_args_out;
          uint64_t max_object_threadgroups;
          uint16_t control_point_count;
          uint16_t patch_per_group;
          uint32_t end_of_command;
        };
        auto [mapped_task_data, task_data_buffer, task_data_buffer_offset] =
            queue_.AllocateArgumentBuffer(seq_id_, sizeof(TS_MARSHAL_TASK) * task_count);
        auto tasks_data = (TS_MARSHAL_TASK *)mapped_task_data;
        for (unsigned i = 0; i<task_count; i++) {
          auto & task = data->ts_arg_marshal_tasks[i];
          tasks_data[i].draw_args = task.draw_arguments_va;
          tasks_data[i].dispatch_args_out = task.dispatch_arguments_va;
          tasks_data[i].max_object_threadgroups = task.max_object_threadgroups;
          tasks_data[i].control_point_count = task.control_point_count;
          tasks_data[i].patch_per_group = task.patch_per_group;
          tasks_data[i].end_of_command = 0;
          encoder.useResource(task.draw_arguments, WMTResourceUsageRead, WMTRenderStageVertex);
          encoder.useResource(task.dispatch_arguments_buffer, WMTResourceUsageWrite, WMTRenderStageVertex);
        }
        tasks_data[task_count - 1].end_of_command = 1;
        emulated_cmd.MarshalTSDispatchArguments(encoder, task_data_buffer, task_data_buffer_offset);
      }
      if (data->gs_arg_marshal_tasks.size() > 0 || data->ts_arg_marshal_tasks.size() > 0) {
        encoder.memoryBarrier(
            WMTBarrierScopeBuffers, WMTRenderStageVertex,
            WMTRenderStageVertex | WMTRenderStageMesh | WMTRenderStageObject
        );
      }
      encoder.encodeCommands(&data->cmd_head);
      data->fence_update_vertex.forEach(
          data->fence_update, // if a fence is updated at fragment, no need to update again pre-raster
          [&](auto id) { encoder.updateFence(fence_pool_[id], WMTRenderStageFragment); },
          [&](auto id) { encoder.updateFence(fence_pool_[id], WMTRenderStagePreRaster); }
      );
      encoder.endEncoding();
      data->~RenderEncoderData();
      break;
    }
    case EncoderType::Compute: {
      auto data = static_cast<ComputeEncoderData *>(current);
      auto encoder = cmdbuf.computeCommandEncoder(true);
      data->fence_wait.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id]); });
      struct wmtcmd_compute_setbuffer setcmd;
      setcmd.type = WMTComputeCommandSetBuffer;
      setcmd.next.set(nullptr);
      setcmd.buffer = data->allocated_argbuf;
      setcmd.offset = 0;
      setcmd.index = SM50_BINDING_INDEX_CONSTANT_BUFFER;
      encoder.encodeCommands((const wmtcmd_compute_nop *)&setcmd);
      setcmd.index = SM50_BINDING_INDEX_ARGUMENT_TABLE;
      encoder.encodeCommands((const wmtcmd_compute_nop *)&setcmd);
      encoder.encodeCommands(&data->cmd_head);
      data->fence_update.forEach([&](auto id) { encoder.updateFence(fence_pool_[id]); });
      encoder.endEncoding();
      data->~ComputeEncoderData();
      break;
    }
    case EncoderType::Blit: {
      auto data = static_cast<BlitEncoderData *>(current);
      auto encoder = cmdbuf.blitCommandEncoder();
      data->fence_wait.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id]); });
      encoder.encodeCommands(&data->cmd_head);
      data->fence_update.forEach([&](auto id) { encoder.updateFence(fence_pool_[id]); });
      encoder.endEncoding();
      data->~BlitEncoderData();
      break;
    }
    case EncoderType::Present: {
      auto data = static_cast<PresentData *>(current);
      auto t0 = clock::now();
      auto drawable = data->presenter->encodeCommands(
          cmdbuf, data->backbuffer, data->metadata,
          [&](WMT::RenderCommandEncoder encoder) {
            data->fence_wait.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id], WMTRenderStageFragment); });
          },
          [&](WMT::RenderCommandEncoder encoder) {
            data->fence_update.forEach([&](auto id) { encoder.updateFence(fence_pool_[id], WMTRenderStageFragment); });
          }
      );
      auto t1 = clock::now();
      currentFrameStatistics().drawable_blocking_interval += (t1 - t0);
      /* iOS-Madeira 2026-07-03 EXPERIMENT: always plain presentDrawable.
       * presentDrawableAfterMinimumDuration schedules each frame relative
       * to the PREVIOUS frame's completed on-glass presentation. On iOS 27
       * our layer's presentations only complete when the render server is
       * forced to re-composite (screenshots advance exactly one frame;
       * touches/normal transactions do nothing), so the min-duration chain
       * stalls at ~1 present/s with frames invisibly queued. Plain
       * presentDrawable requests immediate presentation, bypassing the
       * stalled timeline. Revert to the conditional below if this doesn't
       * discriminate. */
      (void)data->after;
      /* nil drawable = RAW-mode frame skip (mailbox) — nothing to present */
      if (drawable)
        cmdbuf.presentDrawable(drawable);
      data->~PresentData();
      break;
    }
    case EncoderType::Clear: {
      auto data = static_cast<ClearEncoderData *>(current);
      {
        WMTRenderPassInfo info;
        WMT::InitializeRenderPassInfo(info);
        if (data->clear_dsv) {
          if (data->clear_dsv & 1) {
            info.depth.clear_depth = data->depth_stencil.first;
            info.depth.texture = data->attachment.texture();
            info.depth.load_action = WMTLoadActionClear;
            info.depth.store_action = WMTStoreActionStore;
          }
          if (data->clear_dsv & 2) {
            info.stencil.clear_stencil = data->depth_stencil.second;
            info.stencil.texture = data->attachment.texture();
            info.stencil.load_action = WMTLoadActionClear;
            info.stencil.store_action = WMTStoreActionStore;
          }
          info.render_target_width = data->width;
          info.render_target_height = data->height;
        } else {
          info.colors[0].clear_color = data->color;
          info.colors[0].texture = data->attachment.texture();
          info.colors[0].load_action = WMTLoadActionClear;
          info.colors[0].store_action = WMTStoreActionStore;
        }
        info.render_target_array_length = data->array_length;
        auto encoder = cmdbuf.renderCommandEncoder(info);
        encoder.setLabel(WMT::String::string("ClearPass", WMTUTF8StringEncoding));
        data->fence_wait.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id], WMTRenderStageFragment); });
        data->fence_update.forEach([&](auto id) { encoder.updateFence(fence_pool_[id], WMTRenderStageFragment); });
        encoder.endEncoding();
      }
      data->~ClearEncoderData();
      break;
    }
    case EncoderType::Resolve: {
      auto data = static_cast<ResolveEncoderData *>(current);
      /* MADEIRA (WOW64_DESIGN.md section 7.11): the Direct3D 9 depth resolve.
       * Point resolve of a multisampled depth surface: a depth-only render pass
       * whose fragment shader reads sample 0 of the source (bound as a fragment
       * depth texture) and writes the destination depth attachment. Only the
       * depth aspect is resolved; a depth-stencil source's stencil is not
       * carried, matching wined3d and DXVK. */
      if (data->is_depth) {
        auto src_texture = data->src.texture();
        auto dst_texture = data->dst.texture();
        if (!src_texture || !dst_texture) {
          WARN("skipped a depth resolve with a missing attachment, encoder=", data->id);
          data->~ResolveEncoderData();
          break;
        }
        auto *dst_allocation = data->dst.ptr() ? data->dst->allocation : nullptr;
        auto *dst_descriptor = dst_allocation ? dst_allocation->descriptor : nullptr;

        WMTRenderPassInfo info;
        WMT::InitializeRenderPassInfo(info);
        info.depth.texture = dst_texture;
        info.depth.load_action = WMTLoadActionDontCare;
        info.depth.store_action = WMTStoreActionStore;
        if (dst_descriptor) {
          info.render_target_width = dst_descriptor->width(data->dst->key);
          info.render_target_height = dst_descriptor->height(data->dst->key);
        }
        info.render_target_array_length = 1;
        info.default_raster_sample_count = 1;

        if (!depth_resolve_dss_) {
          WMTDepthStencilInfo ds_info = {};
          ds_info.depth_compare_function = WMTCompareFunctionAlways;
          ds_info.depth_write_enabled = true;
          depth_resolve_dss_ = device_.newDepthStencilState(ds_info);
        }

        auto encoder = cmdbuf.renderCommandEncoder(info);
        encoder.setLabel(WMT::String::string("DepthResolvePass", WMTUTF8StringEncoding));
        struct ResolveMetadata {
          uint32_t src_origin[2];
          uint32_t dst_origin[2];
          uint32_t size[2];
        } metadata = {};
        metadata.src_origin[0] = data->src_rect ? data->src_rect->x : 0;
        metadata.src_origin[1] = data->src_rect ? data->src_rect->y : 0;
        metadata.dst_origin[0] = data->dst_origin.x;
        metadata.dst_origin[1] = data->dst_origin.y;
        metadata.size[0] = data->resolve_size.width ? data->resolve_size.width : info.render_target_width;
        metadata.size[1] = data->resolve_size.height ? data->resolve_size.height : info.render_target_height;
        encoder.setRenderPipelineState(data->pso);
        encoder.setDepthStencilState(depth_resolve_dss_);
        encoder.setFragmentTexture(src_texture, 0);
        encoder.setFragmentBytes(&metadata, sizeof(metadata), 0);
        encoder.setViewport(
            {double(metadata.dst_origin[0]), double(metadata.dst_origin[1]), double(metadata.size[0]),
             double(metadata.size[1]), 0.0, 1.0}
        );
        encoder.drawPrimitives(WMTPrimitiveTypeTriangle, 0, 3);
        encoder.endEncoding();
        data->~ResolveEncoderData();
        break;
      }
      /* MADEIRA: the shader colour resolve, for a sub-rect, an offset
       * destination or a format-converting resolve, none of which Metal's own
       * multisample-resolve store action can express. */
      if (data->pso) {
        auto src_texture = data->src.texture();
        auto dst_texture = data->dst.texture();
        if (!src_texture || !dst_texture) {
          WARN("skipped a shader resolve with a missing attachment, encoder=", data->id);
          data->~ResolveEncoderData();
          break;
        }
        auto *dst_allocation = data->dst.ptr() ? data->dst->allocation : nullptr;
        auto *dst_descriptor = dst_allocation ? dst_allocation->descriptor : nullptr;

        WMTRenderPassInfo info;
        WMT::InitializeRenderPassInfo(info);
        info.colors[0].texture = dst_texture;
        info.colors[0].load_action = WMTLoadActionLoad;
        info.colors[0].store_action = WMTStoreActionStore;
        if (dst_descriptor) {
          info.render_target_width = dst_descriptor->width(data->dst->key);
          info.render_target_height = dst_descriptor->height(data->dst->key);
        }
        info.render_target_array_length = 1;
        info.default_raster_sample_count = 1;

        auto encoder = cmdbuf.renderCommandEncoder(info);
        encoder.setLabel(WMT::String::string("ShaderResolvePass", WMTUTF8StringEncoding));
        struct ResolveMetadata {
          uint32_t src_origin[2];
          uint32_t dst_origin[2];
          uint32_t size[2];
        } metadata = {};
        metadata.src_origin[0] = data->src_rect ? data->src_rect->x : 0;
        metadata.src_origin[1] = data->src_rect ? data->src_rect->y : 0;
        metadata.dst_origin[0] = data->dst_origin.x;
        metadata.dst_origin[1] = data->dst_origin.y;
        metadata.size[0] = data->resolve_size.width ? data->resolve_size.width : info.render_target_width;
        metadata.size[1] = data->resolve_size.height ? data->resolve_size.height : info.render_target_height;
        encoder.setRenderPipelineState(data->pso);
        encoder.setFragmentTexture(src_texture, 0);
        encoder.setFragmentBytes(&metadata, sizeof(metadata), 0);
        encoder.setViewport(
            {double(metadata.dst_origin[0]), double(metadata.dst_origin[1]), double(metadata.size[0]),
             double(metadata.size[1]), 0.0, 1.0}
        );
        encoder.drawPrimitives(WMTPrimitiveTypeTriangle, 0, 3);
        encoder.endEncoding();
        data->~ResolveEncoderData();
        break;
      }
      {
        WMTRenderPassInfo info;
        WMT::InitializeRenderPassInfo(info);
        info.colors[0].texture = data->src.texture();
        info.colors[0].load_action = WMTLoadActionLoad;
        info.colors[0].store_action = WMTStoreActionStoreAndMultisampleResolve;
        info.colors[0].resolve_texture = data->dst.texture();

        auto encoder = cmdbuf.renderCommandEncoder(info);
        encoder.setLabel(WMT::String::string("ResolvePass", WMTUTF8StringEncoding));
        data->fence_wait.forEach([&](auto id) { encoder.waitForFence(fence_pool_[id], WMTRenderStageFragment); });
        data->fence_update.forEach([&](auto id) { encoder.updateFence(fence_pool_[id], WMTRenderStageFragment); });
        encoder.endEncoding();
      }
      data->~ResolveEncoderData();
      break;
    }
    /* MADEIRA (WOW64_DESIGN.md section 7.11): the Direct3D 9 StretchRect
     * render-pass scale. Samples the source through a cached PSO + sampler and
     * stores into a viewport-restricted region of the destination. */
    case EncoderType::StretchBlit: {
      auto data = static_cast<StretchBlitEncoderData *>(current);
      {
        auto *dst_allocation = data->dst.ptr() ? data->dst->allocation : nullptr;
        auto *dst_descriptor = dst_allocation ? dst_allocation->descriptor : nullptr;

        WMTRenderPassInfo info;
        WMT::InitializeRenderPassInfo(info);
        info.colors[0].texture = data->dst.texture();
        info.colors[0].load_action = WMTLoadActionLoad;
        info.colors[0].store_action = WMTStoreActionStore;
        if (dst_descriptor) {
          info.render_target_width = dst_descriptor->width(data->dst->key);
          info.render_target_height = dst_descriptor->height(data->dst->key);
          info.render_target_array_length = 1;
          // A single-sample -> multisample StretchRect broadcasts the sampled
          // source into every sample, so the pass raster count follows the
          // destination (1 for the common single-sample dst, unchanged).
          info.default_raster_sample_count = dst_descriptor->sampleCount();
        } else {
          info.default_raster_sample_count = 1;
        }

        auto encoder = cmdbuf.renderCommandEncoder(info);
        encoder.setLabel(WMT::String::string("StretchBlitPass", WMTUTF8StringEncoding));
        if (data->pso && data->sampler) {
          struct {
            float src_uv_origin[2];
            float src_uv_size[2];
          } metadata{};
          metadata.src_uv_origin[0] = data->src_uv_origin[0];
          metadata.src_uv_origin[1] = data->src_uv_origin[1];
          metadata.src_uv_size[0] = data->src_uv_size[0];
          metadata.src_uv_size[1] = data->src_uv_size[1];
          encoder.setRenderPipelineState(data->pso);
          encoder.setFragmentTexture(data->src.texture(), 0);
          encoder.setFragmentSamplerState(data->sampler, 0);
          encoder.setFragmentBytes(&metadata, sizeof(metadata), 0);
          encoder.setViewport(
              {double(data->dst_origin.x), double(data->dst_origin.y), double(data->dst_size.width),
               double(data->dst_size.height), 0.0, 1.0}
          );
          encoder.drawPrimitives(WMTPrimitiveTypeTriangle, 0, 3);
        }
        encoder.endEncoding();
      }
      data->~StretchBlitEncoderData();
      break;
    }
    case EncoderType::SpatialUpscale: {
      auto data = static_cast<SpatialUpscaleData *>(current);

      auto begin_scaler = cmdbuf.blitCommandEncoder();
      begin_scaler.setLabel(WMT::String::string("BeginScaler", WMTUTF8StringEncoding));
      data->fence_wait.forEach([&](auto id) { begin_scaler.waitForFence(fence_pool_[id]); });
      begin_scaler.updateFence(data->scaler->fence());
      begin_scaler.endEncoding();

      cmdbuf.encodeSpatialScale(data->scaler->scaler(), data->backbuffer, data->upscaled, data->scaler->fence());

      auto end_scaler = cmdbuf.blitCommandEncoder();
      end_scaler.waitForFence(data->scaler->fence());
      end_scaler.setLabel(WMT::String::string("EndScaler", WMTUTF8StringEncoding));
      data->fence_update.forEach([&](auto id) { end_scaler.updateFence(fence_pool_[id]); });
      end_scaler.endEncoding();

      data->~SpatialUpscaleData();
      break;
    }
    case EncoderType::SignalEvent: {
      auto data = static_cast<SignalEventData *>(current);
      cmdbuf.encodeSignalEvent(data->event, data->value);
      data->~SignalEventData();
      break;
    }
    case EncoderType::WaitForEvent: {
      auto data = static_cast<WaitForEventData *>(current);
      cmdbuf.encodeWaitForEvent(data->event, data->value);
      data->~WaitForEventData();
      break;
    }
    case EncoderType::TemporalUpscale: {
      auto data = static_cast<TemporalUpscaleData *>(current);

      auto begin_scaler = cmdbuf.blitCommandEncoder();
      begin_scaler.setLabel(WMT::String::string("BeginScaler", WMTUTF8StringEncoding));
      data->fence_wait.forEach([&](auto id) { begin_scaler.waitForFence(fence_pool_[id]); });
      begin_scaler.updateFence(data->scaler->fence());
      begin_scaler.endEncoding();

      cmdbuf.encodeTemporalScale(
          data->scaler->scaler(), data->input, data->output, data->depth, data->motion_vector, data->exposure,
          data->scaler->fence(), data->props
      );

      auto end_scaler = cmdbuf.blitCommandEncoder();
      end_scaler.waitForFence(data->scaler->fence());
      end_scaler.setLabel(WMT::String::string("EndScaler", WMTUTF8StringEncoding));
      data->fence_update.forEach([&](auto id) { end_scaler.updateFence(fence_pool_[id]); });
      end_scaler.endEncoding();
      data->~TemporalUpscaleData();
      break;
    }
    case EncoderType::SampleTimestamp: {
      auto data = static_cast<SampleTimestampData *>(current);
      if (auto readback = readbacks.timestamp.get(); readback->sampleBuffer()) {

        /**
        Since Metal driver may change the execution order of encoders, implement a "barrier" to prevent that
        FIXME: Not an elegant implementation, should get rid of it when fence-based synchronization is done
        */
        barrierOnQueue(cmdbuf);

        WMTSampleBufferAttachmentInfo sample_buffer_info{};
        sample_buffer_info.sample_buffer = readback->sampleBuffer();
        sample_buffer_info.start_of_encoder_sample_index = data->readback_index;
        sample_buffer_info.end_of_encoder_sample_index = ~0ull; /* MTLCounterDontSample */
        auto encoder = cmdbuf.blitCommandEncoderWithSampleBuffers(&sample_buffer_info, 1);
        encoder.setLabel(WMT::String::string("SampleTimestamp", WMTUTF8StringEncoding));
        {
          /**
          `sampleBufferAttachments` does not work when the blit encoder is empty, just do something
          FIXME: potential perf overhead?
          */
          struct wmtcmd_blit_fillbuffer fill;
          fill.next.set(nullptr);
          fill.type = WMTBlitCommandFillBuffer;
          fill.buffer = dummy_cbuffer_;
          fill.offset = 0;
          fill.length = 4;
          fill.value = 0;
          MTLBlitCommandEncoder_encodeCommands(encoder, (const struct wmtcmd_base *)&fill);
        }
        encoder.endEncoding();

      } else {
        // Use timestamp from command buffer's `gpuEndTime`
      }
      data->~SampleTimestampData();
      break;
    }
    default:
      break;
    }
    encoder_index--;
  }
  encoder_head.next = nullptr;
  encoder_last = &encoder_head;
  encoder_count_ = 0;

  cmdbuf.encodeSignalEvent(queue_.event, event_seq_id);

  for (size_t i = cpu_buffer_chunks_.size() - 1; i > current_buffer_chunk_; i--) {
    if (++cpu_buffer_chunks_[i].underused_times > kEncodingContextCPUHeapLifetime) {
      cpu_buffer_chunks_.pop_back();
    }
  }

  return readbacks;
}

DXMT_ENCODER_LIST_OP
ArgumentEncodingContext::checkEncoderRelation(EncoderData *former, EncoderData *latter) {

  if (former->type == EncoderType::Null)
    return DXMT_ENCODER_LIST_OP_SWAP;
  if (latter->type == EncoderType::Null)
    return DXMT_ENCODER_LIST_OP_SWAP;
  if (former->type == EncoderType::SignalEvent)
    return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
  if (latter->type == EncoderType::SignalEvent)
    return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
  if (former->type == EncoderType::WaitForEvent)
    return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
  if (latter->type == EncoderType::WaitForEvent)
    return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
  if (former->type == EncoderType::SampleTimestamp)
    return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
  if (latter->type == EncoderType::SampleTimestamp)
    return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;

  while (former->type != latter->type) {
    if (former->type == EncoderType::Clear && latter->type == EncoderType::Render) {
      auto render = reinterpret_cast<RenderEncoderData *>(latter);
      auto clear = reinterpret_cast<ClearEncoderData *>(former);

      if (render->render_target_array_length != clear->array_length)
        break;

      // MADEIRA (ml-er12): retire a clear only where the pass took it. Ported
      // from gamesir-labs/dxmt 0ff0b5c723 (David Acevedo, LGPL-2.1+). A matched
      // attachment that is not Load already carries another clear, so this one
      // cannot go into the pass descriptor; it stays its own encoder (one more
      // pass) instead of being dropped. MADEIRA_DXMT_KEEP_CLEAR=0 restores the
      // old drop.
      static const bool keep_clear = env::getEnvVar("MADEIRA_DXMT_KEEP_CLEAR") != "0";

      if (clear->clear_dsv) {
        if (auto depth_attachment = isClearDepthSignatureMatched(clear, render)) {
          if (depth_attachment->load_action == WMTLoadActionLoad) {
            depth_attachment->clear_depth = clear->depth_stencil.first;
            depth_attachment->load_action = WMTLoadActionClear;
            clear->clear_dsv &= ~1;
          } else if (!keep_clear) {
            clear->clear_dsv &= ~1;
          }
        }
        if (auto stencil_attachment = isClearStencilSignatureMatched(clear, render)) {
          if (stencil_attachment->load_action == WMTLoadActionLoad) {
            stencil_attachment->clear_stencil = clear->depth_stencil.second;
            stencil_attachment->load_action = WMTLoadActionClear;
            clear->clear_dsv &= ~2;
          } else if (!keep_clear) {
            clear->clear_dsv &= ~2;
          }
        }
        if (clear->clear_dsv == 0) {
          render->fence_update.merge(clear->fence_update);
          render->fence_wait.merge(clear->fence_wait);
          render->fence_wait.subtract(clear->fence_update);
          currentFrameStatistics().clear_pass_optimized++;
          clear->~ClearEncoderData();
          clear->next = nullptr;
          clear->type = EncoderType::Null;
          return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
        }
      } else {
        if (auto attachment = isClearColorSignatureMatched(clear, render)) {
          if (keep_clear && attachment->load_action != WMTLoadActionLoad)
            break; // ml-er12: keep the clear as its own encoder
          if (attachment->load_action == WMTLoadActionLoad) {
            attachment->load_action = WMTLoadActionClear;
            attachment->clear_color = clear->color;
          }
          render->fence_update.merge(clear->fence_update);
          render->fence_wait.merge(clear->fence_wait);
          render->fence_wait.subtract(clear->fence_update);
          currentFrameStatistics().clear_pass_optimized++;
          clear->~ClearEncoderData();
          clear->next = nullptr;
          clear->type = EncoderType::Null;
          return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
        }
      }
      break;
    }
    if (latter->type == EncoderType::Clear && former->type == EncoderType::Render) {
      auto render = reinterpret_cast<RenderEncoderData *>(former);
      auto clear = reinterpret_cast<ClearEncoderData *>(latter);

      // MADEIRA (ml1190): DXMT_CLEAR_DISCARD_STORE is a Madeira switch
      // (util_madeira_switch.hpp), on by default only in the i386 build.
      static const bool discardColor = [] {
        const bool enabled = madeiraSwitch("DXMT_CLEAR_DISCARD_STORE");
        if (enabled)
          Logger::info("[clear-store] ml1190 enabled (DXMT_CLEAR_DISCARD_STORE=0 disables)");
        return enabled;
      }();
      // A full clear makes the preceding color store dead. Keep dependency
      // tracking intact, and only match the exact view and covered subresource.
      // Resolve stores and partial clears must retain their original behavior.
      if (discardColor && !clear->clear_dsv && clear->attachment &&
          clear->array_length == render->render_target_array_length &&
          clear->width == render->render_target_width && clear->height == render->render_target_height) {
        for (unsigned i = 0; i < render->render_target_count; ++i) {
          auto &color = render->colors[i];
          if (color.attachment == clear->attachment && !color.level && !color.slice && !color.depth_plane &&
              !color.resolve_attachment && color.store_action == WMTStoreActionStore) {
            color.store_action = WMTStoreActionDontCare;
            static std::atomic<uint64_t> saved{0};
            const auto total = saved.fetch_add(1, std::memory_order_relaxed) + 1;
            if (total <= 4 || !(total % 4096))
              Logger::warn(str::format("[clear-store] ml1190 overwritten color stores skipped=", total));
          }
        }
      }

      // DontCare can be used because it's going to be cleared anyway
      // just keep in mind DontCare != DontStore
      if (clear->clear_dsv & 1 && render->depth.attachment == clear->attachment)
        render->depth.store_action = WMTStoreActionDontCare;
      if (clear->clear_dsv & 2 && render->stencil.attachment == clear->attachment)
        render->stencil.store_action = WMTStoreActionDontCare;
    }
    if (former->type == EncoderType::Render && latter->type == EncoderType::Resolve) {
      auto render = reinterpret_cast<RenderEncoderData *>(former);
      auto resolve = reinterpret_cast<ResolveEncoderData *>(latter);
      auto result = isResolveSignatureMatched(render, resolve);
      if (result.src) {
        result.src->store_action = WMTStoreActionStoreAndMultisampleResolve;
        result.src->resolve_attachment = result.dst;
        render->fence_update.merge(resolve->fence_update);
        render->fence_wait.merge(resolve->fence_wait);
        render->fence_wait.subtract(resolve->fence_update);

        currentFrameStatistics().resolve_pass_optimized++;
        resolve->~ResolveEncoderData();
        resolve->next = nullptr;
        resolve->type = EncoderType::Null;
        return DXMT_ENCODER_LIST_OP_SWAP; // carry on (RENDER -> RESOLVE -> RESOLVE -> ...)
      }
    }
    return hasDataDependency(latter, former) ? DXMT_ENCODER_LIST_OP_SYNCHRONIZE : DXMT_ENCODER_LIST_OP_SWAP;
  }

  if (former->type == EncoderType::Render) {
    auto r1 = reinterpret_cast<RenderEncoderData *>(latter);
    auto r0 = reinterpret_cast<RenderEncoderData *>(former);

    if (isEncoderSignatureMatched(r0, r1) &&
        // can't merge if latter's vertex wait for former's fragment
        !r1->fence_wait_vertex.intersectedWith(r0->fence_update)) {
      for (unsigned i = 0; i < r0->render_target_count; i++) {
        auto &a0 = r0->colors[i];
        auto &a1 = r1->colors[i];
        a1.load_action = a0.load_action;
        a1.clear_color = a0.clear_color;
      }

      r1->depth.load_action = r0->depth.load_action;
      r1->depth.clear_depth = r0->depth.clear_depth;
      r1->depth.store_action = r0->depth.store_action;
      r1->stencil.load_action = r0->stencil.load_action;
      r1->stencil.clear_stencil = r0->stencil.clear_stencil;
      r1->stencil.store_action = r0->stencil.store_action;

      if ((void *)r0->cmd_tail != &r0->cmd_head) {
        /* MADEIRA (pass-merge-argbuf-1): only reached with different
         * argument buffers when MADEIRA_PASS_MERGE_ARGBUF=1 (see
         * madeiraPassMergeArgbufAllowed). r0's commands were recorded against
         * r0's argument buffer and the merged encoder binds r1's at its start,
         * so r0's commands get r0's buffer bound in front of them (once: a
         * pass that already starts with its own binding keeps it), and r1's
         * buffer is bound again where r1's commands begin. */
        if (r0->allocated_argbuf != r1->allocated_argbuf) {
          if (!r0->madeira_argbuf_inline) {
            auto [head, tail] = madeiraArgbufBindChain(r0->allocated_argbuf);
            tail->next.set(r0->cmd_head.next.get());
            r0->cmd_head.next.set(head);
          }
          auto [head, tail] = madeiraArgbufBindChain(r1->allocated_argbuf);
          r0->cmd_tail->next.set(head);
          r0->cmd_tail = tail;
          r1->madeira_argbuf_inline = true;
          currentFrameStatistics().render_pass_argbuf_merged++;
        } else if (r0->madeira_argbuf_inline) {
          r1->madeira_argbuf_inline = true;
        }
        r0->cmd_tail->next.set(r1->cmd_head.next.get());
        r1->cmd_head.next.set(r0->cmd_head.next.get());
        r0->cmd_head.next.set(nullptr);
        r0->cmd_tail = (wmtcmd_base *)&r0->cmd_head;
      }
      r1->use_tessellation = r0->use_tessellation || r1->use_tessellation;
      r1->use_geometry = r0->use_geometry || r1->use_geometry;
      r1->use_emulated_so = r0->use_emulated_so || r1->use_emulated_so;
      std::move(
        r1->gs_arg_marshal_tasks.begin(),
        r1->gs_arg_marshal_tasks.end(),
        std::back_inserter(r0->gs_arg_marshal_tasks)
      );
      std::move(
        r1->ts_arg_marshal_tasks.begin(),
        r1->ts_arg_marshal_tasks.end(),
        std::back_inserter(r0->ts_arg_marshal_tasks)
      );
      r1->gs_arg_marshal_tasks = std::move(r0->gs_arg_marshal_tasks);
      r1->ts_arg_marshal_tasks = std::move(r0->ts_arg_marshal_tasks);
      r1->use_visibility_result = r0->use_visibility_result || r1->use_visibility_result;

      r1->fence_update.merge(r0->fence_update);
      r1->fence_wait.merge(r0->fence_wait);
      r1->fence_wait.subtract(r0->fence_update);
      r1->fence_update_vertex.merge(r0->fence_update_vertex);
      r1->fence_wait_vertex.merge(r0->fence_wait_vertex);
      r1->fence_wait_vertex.subtract(r0->fence_update_vertex);

      // just in case
      r1->fence_wait.subtract(r0->fence_update_vertex);
      /*
      r1->fence_wait_vertex.subtract(r0->fence_update);
      does not make sense
      */

      currentFrameStatistics().render_pass_optimized++;
      r0->~RenderEncoderData();
      r0->next = nullptr;
      r0->type = EncoderType::Null;

      return DXMT_ENCODER_LIST_OP_SYNCHRONIZE;
    }
  }

  return hasDataDependency(latter, former) ? DXMT_ENCODER_LIST_OP_SYNCHRONIZE : DXMT_ENCODER_LIST_OP_SWAP;
}

bool
ArgumentEncodingContext::hasDataDependency(EncoderData *latter, EncoderData *former) {
  if (former->type == EncoderType::Render) {
    auto r0 = reinterpret_cast<RenderEncoderData *>(former);
    FenceSet fence_wait_r0 = r0->fence_wait.unionOf(r0->fence_wait_vertex);
    FenceSet fence_update_r0 = r0->fence_update_vertex.unionOf(r0->fence_update);
    if (latter->type == EncoderType::Render) {
      auto r1 = reinterpret_cast<RenderEncoderData *>(latter);
      FenceSet fence_wait_r1 = r1->fence_wait.unionOf(r1->fence_wait_vertex);
      FenceSet fence_update_r1 = r1->fence_update_vertex.unionOf(r1->fence_update);
      return fence_update_r0.intersectedWith(fence_wait_r1) || fence_update_r1.intersectedWith(fence_wait_r0);
    }
    return fence_update_r0.intersectedWith(latter->fence_wait) || latter->fence_update.intersectedWith(fence_wait_r0);
  }
  if (latter->type == EncoderType::Render) {
    auto r1 = reinterpret_cast<RenderEncoderData *>(latter);
    FenceSet fence_wait = r1->fence_wait.unionOf(r1->fence_wait_vertex);
    FenceSet fence_update = r1->fence_update_vertex.unionOf(r1->fence_update);
    return former->fence_update.intersectedWith(fence_wait) || fence_update.intersectedWith(former->fence_wait);
  }
  return former->fence_update.intersectedWith(latter->fence_wait) ||
         latter->fence_update.intersectedWith(former->fence_wait);
}

/* MADEIRA (pass-merge-argbuf-1): merge two render passes that draw to the same
 * attachments but were given different argument buffers. Upstream refuses
 * that merge, so each such pair costs Metal an extra render pass: every
 * attachment is stored at the end of the first and loaded again at the start
 * of the second. A.A.U. Black Site's [FRAME_STATS] show 76-82 render passes a
 * frame and 0 merged ("renderpass=81+0", logs/golden-202-2026-12-12/
 * A.A.U-Black-Site.exe-2026-12-12_17-33-26.txt); how many of them are such
 * pairs is what FRAME_STATS' argbuf-split= now shows.
 *
 * Off by default; MADEIRA_PASS_MERGE_ARGBUF=1 turns it on (any value but 0).
 * Never in the 32-bit (i386) build, whose commands can carry the argument
 * buffer's GPU address, and never for passes that use geometry,
 * tessellation or emulated stream output (they bind the argument buffer to
 * more stages and slots than the re-bind below covers). */
bool
ArgumentEncodingContext::madeiraPassMergeArgbufAllowed(RenderEncoderData *r0, RenderEncoderData *r1) {
#if defined(__i386__)
  (void)r0;
  (void)r1;
  return false;
#else
  static const bool enabled = [] {
    const std::string value = env::getEnvVar("MADEIRA_PASS_MERGE_ARGBUF");
    const bool on = !value.empty() && value != "0";
    if (on)
      Logger::info("[pass-merge] rev=pass-merge-argbuf-1 on (MADEIRA_PASS_MERGE_ARGBUF=0 or unset turns it off)");
    return on;
  }();
  if (!enabled)
    return false;
  if (r0->use_geometry || r0->use_tessellation || r0->use_emulated_so)
    return false;
  if (r1->use_geometry || r1->use_tessellation || r1->use_emulated_so)
    return false;
  if (!r0->allocated_argbuf || !r1->allocated_argbuf)
    return false;
  return true;
#endif
}

/* The same five bindings the Render case of the encode step makes at the start
 * of a pass without geometry/tessellation/stream output, as commands. */
std::pair<wmtcmd_base *, wmtcmd_base *>
ArgumentEncodingContext::madeiraArgbufBindChain(WMT::Buffer &buffer) {
  static const struct {
    WMTRenderCommandType type;
    uint8_t index;
  } kBinds[] = {
      {WMTRenderCommandSetVertexBuffer, SM50_BINDING_INDEX_VERTEX_BUFFER},
      {WMTRenderCommandSetVertexBuffer, SM50_BINDING_INDEX_CONSTANT_BUFFER},
      {WMTRenderCommandSetVertexBuffer, SM50_BINDING_INDEX_ARGUMENT_TABLE},
      {WMTRenderCommandSetFragmentBuffer, SM50_BINDING_INDEX_CONSTANT_BUFFER},
      {WMTRenderCommandSetFragmentBuffer, SM50_BINDING_INDEX_ARGUMENT_TABLE},
  };
  wmtcmd_base *head = nullptr;
  wmtcmd_base *tail = nullptr;
  for (auto &bind : kBinds) {
    auto cmd = (wmtcmd_render_setbuffer *)allocate_cpu_heap(sizeof(wmtcmd_render_setbuffer), 16);
    std::memset((void *)cmd, 0, sizeof(wmtcmd_render_setbuffer));
    cmd->type = bind.type;
    cmd->next.set(nullptr);
    cmd->buffer = buffer.handle;
    cmd->offset = 0;
    cmd->index = bind.index;
    if (tail)
      tail->next.set(cmd);
    else
      head = (wmtcmd_base *)cmd;
    tail = (wmtcmd_base *)cmd;
  }
  return {head, tail};
}

/* fix: aau-compute-pass-merge (rev=pass-merge-compute-1; off unless
 * MADEIRA_PASS_MERGE_COMPUTE=1; credit camhawk).
 *
 * Evidence (205 iPhone log, A.A.U. Black Site, Unity 2022.3 HDRP on D3D11):
 * 15 fps, GPU 51.6 ms/frame, of which compute ~456 ms/s in ~930 compute
 * passes/s (0.14-0.6 ms each; the top one 1643/s x 0.355 ms), ~60 compute
 * encoders a frame. Upstream DXMT never merges two compute encoders
 * (flushCommands' optimizer only moves Clear and Render encoders), so every
 * D3D11 compute pass that a ClearUnorderedAccessView*, a query or an
 * interrupted pass split off is its own Metal compute encoder, each with its
 * own start-up cost and fence wait/update.
 *
 * This merges each compute encoder into the compute encoder directly before
 * it (nothing but merged-away Null encoders between them, after the
 * render/clear optimizer has run, so the order is final). c0 stays, c1 is
 * merged into it and becomes Null:
 *  - a memory barrier (buffers | textures) goes between c0's and c1's
 *    commands. Every DXMT compute encoder is concurrent-dispatch, so without
 *    it c1's dispatches could overlap c0's; the barrier keeps the ordering the
 *    encoder boundary and fence gave (correctness first, always inserted);
 *  - c1's argument buffer is bound again (constant buffer and argument table
 *    slots, offset 0) where c1's commands begin: the same two bindings the
 *    Compute case of the encode step makes at the start of an encoder, which
 *    c1's commands were recorded against;
 *  - c1's commands (with their useResource calls, so residency is the union)
 *    follow;
 *  - c1's fence waits move to the merged encoder's start, minus the fences c0
 *    updates (that dependency is now the barrier); c1's fence update moves to
 *    the merged end with c0's.
 * Not merged (MadeiraComputeMergeBlocker, the same test the compute-pass
 * trace reports): c0 waits on a fence slot c1 updates; c1 has inline fence
 * commands; c1 has an indirect dispatch or executes an indirect command
 * buffer; c1 dispatches before setting its own pipeline; i386. Events,
 * timestamp queries, presents, blits, clears and render passes are their own
 * encoders and end a run. pass-time-1 (MADEIRA_PASS_TIME_TRACE) samples per
 * Metal encoder in winemetal, so a merged encoder just gets one sample pair.
 * FRAME_STATS shows compute=N+M (N left separate, M merged away). */
void
ArgumentEncodingContext::madeiraMergeAdjacentCompute(EncoderData **encoders, unsigned count) {
#if defined(__i386__)
  (void)encoders;
  (void)count;
#else
  ComputeEncoderData *c0 = nullptr;
  for (unsigned k = 0; k < count; k++) {
    EncoderData *e = encoders[k];
    if (e->type == EncoderType::Null)
      continue;
    if (e->type != EncoderType::Compute) {
      c0 = nullptr;
      continue;
    }
    auto c1 = static_cast<ComputeEncoderData *>(e);
    if (!c0 || MadeiraComputeMergeBlocker(c0, c1) != CptOk) {
      c0 = c1;
      continue;
    }

    auto barrier =
        (wmtcmd_compute_memory_barrier *)allocate_cpu_heap(sizeof(wmtcmd_compute_memory_barrier), 16);
    std::memset((void *)barrier, 0, sizeof(wmtcmd_compute_memory_barrier));
    barrier->type = WMTComputeCommandMemoryBarrier;
    barrier->next.set(nullptr);
    barrier->scope = (WMTBarrierScope)(WMTBarrierScopeBuffers | WMTBarrierScopeTextures);
    c0->cmd_tail->next.set(barrier);
    c0->cmd_tail = (wmtcmd_base *)barrier;

    const uint8_t kRebind[] = {SM50_BINDING_INDEX_CONSTANT_BUFFER, SM50_BINDING_INDEX_ARGUMENT_TABLE};
    for (uint8_t index : kRebind) {
      auto bind = (wmtcmd_compute_setbuffer *)allocate_cpu_heap(sizeof(wmtcmd_compute_setbuffer), 16);
      std::memset((void *)bind, 0, sizeof(wmtcmd_compute_setbuffer));
      bind->type = WMTComputeCommandSetBuffer;
      bind->next.set(nullptr);
      bind->buffer = c1->allocated_argbuf.handle;
      bind->offset = 0;
      bind->index = index;
      c0->cmd_tail->next.set(bind);
      c0->cmd_tail = (wmtcmd_base *)bind;
    }

    if ((void *)c1->cmd_tail != &c1->cmd_head) {
      c0->cmd_tail->next.set(c1->cmd_head.next.get());
      c0->cmd_tail = c1->cmd_tail;
    }

    FenceSet c1_wait = c1->fence_wait;
    c1_wait.subtract(c0->fence_update);
    c0->fence_wait.merge(c1_wait);
    c0->fence_update.merge(c1->fence_update);

    currentFrameStatistics().compute_pass_merged++;
    c1->cmd_head.next.set(nullptr);
    c1->cmd_tail = (wmtcmd_base *)&c1->cmd_head;
    c1->~ComputeEncoderData();
    c1->next = nullptr;
    c1->type = EncoderType::Null;
  }
#endif
}

bool
ArgumentEncodingContext::isEncoderSignatureMatched(RenderEncoderData *r0, RenderEncoderData *r1) {
  // FIXME: it can be different?
  if (r0->render_target_count != r1->render_target_count)
    return false;
  if (r0->dsv_planar_flags != r1->dsv_planar_flags)
    return false;
  if (r0->dsv_readonly_flags != r1->dsv_readonly_flags)
    return false;
  if (r0->render_target_array_length != r1->render_target_array_length)
    return false;
  /**
  In case two encoder has different argument buffer
  It can be further optimized by inserting extra setBuffer() calls
  but let's just simplify it, as it's a rather rare case.
  MADEIRA (pass-merge-argbuf-1): this check moved to the end of the function,
  so the pairs that match in every other way can be counted (FRAME_STATS
  argbuf-split=) and, with MADEIRA_PASS_MERGE_ARGBUF=1, merged by re-binding
  the argument buffer inside the merged pass (see checkEncoderRelation).
  */
  if (r0->dsv_planar_flags & 1) {
    if (r0->depth.attachment != r1->depth.attachment)
      return false;
    if (r0->dsv_readonly_flags & 1) {
      if (r1->depth.load_action == WMTLoadActionClear)
        return false;
    } else {
      if (r0->depth.store_action != WMTStoreActionStore)
        return false;
      if (r1->depth.load_action != WMTLoadActionLoad)
        return false;
    }
  }
  if (r0->dsv_planar_flags & 2) {
    if (r0->stencil.attachment != r1->stencil.attachment)
      return false;
    if (r0->dsv_readonly_flags & 2) {
      if (r1->stencil.load_action == WMTLoadActionClear)
        return false;
    } else {
      if (r0->stencil.store_action != WMTStoreActionStore)
        return false;
      if (r1->stencil.load_action != WMTLoadActionLoad)
        return false;
    }
  }
  for (unsigned i = 0; i < r0->render_target_count; i++) {
    auto &a0 = r0->colors[i];
    auto &a1 = r1->colors[i];
    if (a0.attachment != a1.attachment)
      return false;
    if (a0.depth_plane != a1.depth_plane)
      return false;
    if (!a0.attachment)
      continue;
    if (a0.store_action != WMTStoreActionStore)
      return false;
    if (a1.load_action != WMTLoadActionLoad)
      return false;
  }
  if (r0->allocated_argbuf != r1->allocated_argbuf) {
    /* MADEIRA (pass-merge-argbuf-1): everything else matches; only the
     * argument buffers differ. Upstream gives up here. */
    currentFrameStatistics().render_pass_argbuf_split++;
    return madeiraPassMergeArgbufAllowed(r0, r1);
  }
  return true;
}

RenderEncoderColorAttachmentData *
ArgumentEncodingContext::isClearColorSignatureMatched(ClearEncoderData *clear, RenderEncoderData *render) {
  for (unsigned i = 0; i < render->render_target_count; i++) {
    auto &attachment = render->colors[i];
    if (attachment.attachment == clear->attachment) {
      return &attachment;
    }
  }
  return nullptr;
}

RenderEncoderDepthAttachmentData *
ArgumentEncodingContext::isClearDepthSignatureMatched(ClearEncoderData *clear, RenderEncoderData *render) {
  if ((clear->clear_dsv & 1) == 0)
    return nullptr;
  if (render->depth.attachment != clear->attachment)
    return nullptr;
  return &render->depth;
}

RenderEncoderStencilAttachmentData *
ArgumentEncodingContext::isClearStencilSignatureMatched(ClearEncoderData *clear, RenderEncoderData *render) {
  if ((clear->clear_dsv & 2) == 0)
    return nullptr;
  if (render->stencil.attachment != clear->attachment)
    return nullptr;
  return &render->stencil;
}

ArgumentEncodingContext::ResolveSignatureMatchResult
ArgumentEncodingContext::isResolveSignatureMatched(RenderEncoderData *render, ResolveEncoderData *resolve) {
  ResolveSignatureMatchResult ret{};
  for (unsigned i = 0; i < render->render_target_count; i++) {
    auto &color = render->colors[i];
    if (!color.attachment)
      continue;
    if (color.store_action != WMTStoreActionStore)
      continue;
    if (color.resolve_attachment)
      continue;
    if (color.attachment->allocation != resolve->src->allocation)
      continue;
    if (color.attachment->key == resolve->src->key) {
      ret.src = &color;
      ret.dst = resolve->dst;
      break;
    };
    auto &descriptor_src = resolve->src->allocation->descriptor;
    auto &descriptor_dst = resolve->dst->allocation->descriptor;
    auto color_format = descriptor_src->pixelFormat(color.attachment->key);
    auto view_src_in_color_format = descriptor_src->checkViewUseFormat(resolve->src->key, color_format);
    if (color.attachment->key == view_src_in_color_format) {
      auto view_dst_in_color_format = descriptor_dst->checkViewUseFormat(resolve->dst->key, color_format);
      ret.src = &color;
      ret.dst = descriptor_dst->view(view_dst_in_color_format, resolve->dst->allocation);
      break;
    }
  }
  return ret;
}

template <>
WMT::Reference<WMT::ComputePipelineState>
SimpleCommandContext<ArgumentEncodingContext>::getComputePipeline(std::string name) {
  auto lib = ctx.lib.getLibrary();
  auto func = lib.newFunction(name.c_str());
  if (!func)
    return {};
  WMT::Reference<WMT::Error> err;
  auto pso = ctx.device_.newComputePipelineState(func, err);
  if (err) {
    ERR("Failed to create compute PSO: ", err.description().getUTF8String());
  }
  return pso;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::startComputePass() {
  ctx.startComputePass(0);
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::endPass() {
  ctx.endPass();
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setComputePSO(WMT::ComputePipelineState pso, WMTSize tgsize) {
  auto &setpso = ctx.encodeComputeCommand<wmtcmd_compute_setpso>();
  setpso.type = WMTComputeCommandSetPSO;
  setpso.pso = pso;
  setpso.threadgroup_size = tgsize;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::dispatch(WMTSize size) {
  auto &dispatch = ctx.encodeComputeCommand<wmtcmd_compute_dispatch>();
  dispatch.type = WMTComputeCommandDispatchThreads;
  dispatch.size = size;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setComputeTexture(
    uint32_t index, const Rc<Texture> &texture, uint64_t viewId, int flags
) {
  auto &dst_ = ctx.access(texture, viewId, flags);
  auto &settex = ctx.encodeComputeCommand<wmtcmd_compute_settexture>();
  settex.type = WMTComputeCommandSetTexture;
  settex.texture = dst_.texture;
  settex.index = index;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setComputeTexelBuffer(
    uint32_t index, const Rc<Buffer> &buffer, uint64_t viewId, int flags
) {
  auto [dst_, dst_sub_offset] = ctx.access(buffer, viewId, flags);
  auto &settexbuf = ctx.encodeComputeCommand<wmtcmd_compute_settexture>();
  settexbuf.type = WMTComputeCommandSetTexture;
  settexbuf.texture = dst_.texture;
  settexbuf.index = index;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setComputeBuffer(
    uint32_t index, const Rc<Buffer> &buffer, uint32_t offset, uint32_t length, int flags
) {
  auto [dst_, dst_sub_offset] = ctx.access(buffer, offset, length, flags);
  auto &setbuf = ctx.encodeComputeCommand<wmtcmd_compute_setbuffer>();
  setbuf.type = WMTComputeCommandSetBuffer;
  setbuf.buffer = dst_->buffer();
  setbuf.index = index;
  setbuf.offset = 0; // the `offset` and `length` parameter of this function are just for (potential) hazard tracking,
                     // which we don't need here
}

template <>
void *
SimpleCommandContext<ArgumentEncodingContext>::setComputeBytes(uint32_t index, uint32_t length) {
  auto &setmeta = ctx.encodeComputeCommand<wmtcmd_compute_setbytes>();
  setmeta.type = WMTComputeCommandSetBytes;
  void *temp = ctx.allocate_cpu_heap(length, 16);
  setmeta.bytes.set(temp);
  setmeta.length = length;
  setmeta.index = index;
  return temp;
}

template <>
WMT::Library
SimpleCommandContext<ArgumentEncodingContext>::getDefaultLibrary() {
  return ctx.lib.getLibrary();
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::startRenderPass() {
  auto render = ctx.startRenderPass(0, 0, 0, 0);
  render->render_target_width = 16384;
  render->render_target_height = 16384;
  render->render_target_array_length = 0;
  render->default_raster_sample_count = 1;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setColorAttachment(
    uint32_t index, const Rc<Texture> &texture, uint64_t viewId, uint32_t depth_plane
) {
  auto encoder = static_cast<RenderEncoderData *>(ctx.encoder_current);

  encoder->colors[index].attachment = ctx.access<PipelineStage::Pixel>(texture, viewId, ResourceAccess::Write);
  encoder->colors[index].depth_plane = depth_plane;
  encoder->colors[index].load_action = WMTLoadActionLoad;
  encoder->colors[index].store_action = WMTStoreActionStore;
  encoder->render_target_count = std::max<uint32_t>(encoder->render_target_count, index + 1);
  encoder->render_target_width = std::min<uint32_t>(encoder->render_target_width, texture->width(viewId));
  encoder->render_target_height = std::min<uint32_t>(encoder->render_target_height, texture->height(viewId));
  encoder->render_target_array_length = texture->textureType() == WMTTextureType3D
                                            ? (texture->depth(viewId) - depth_plane)
                                            : texture->arrayLength(viewId);
  encoder->default_raster_sample_count = texture->sampleCount();
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setDepthStencilAttachment(
    const Rc<Texture> &texture, uint64_t viewId, uint32_t dsv_flag
) {
  auto encoder = static_cast<RenderEncoderData *>(ctx.encoder_current);
  if (dsv_flag & 1) {
    encoder->depth.attachment = ctx.access<PipelineStage::Pixel>(texture, viewId, ResourceAccess::Write);
    encoder->depth.load_action = WMTLoadActionLoad;
    encoder->depth.store_action = WMTStoreActionStore;
  }
  if (dsv_flag & 2) {
    encoder->stencil.attachment = ctx.access<PipelineStage::Pixel>(texture, viewId, ResourceAccess::Write);
    encoder->stencil.load_action = WMTLoadActionLoad;
    encoder->stencil.store_action = WMTStoreActionStore;
  }
  encoder->dsv_planar_flags = dsv_flag;
  encoder->render_target_width = std::min<uint32_t>(encoder->render_target_width, texture->width(viewId));
  encoder->render_target_height = std::min<uint32_t>(encoder->render_target_height, texture->height(viewId));
  encoder->render_target_array_length = texture->arrayLength(viewId);
  encoder->default_raster_sample_count = texture->sampleCount();
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setRenderPSO(WMT::RenderPipelineState pso) {
  auto &cmd = ctx.encodeRenderCommand<wmtcmd_render_setpso>();
  cmd.type = WMTRenderCommandSetPSO;
  cmd.pso = pso;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setViewport(WMTViewport viewport) {
  auto &cmd = ctx.encodeRenderCommand<wmtcmd_render_setviewport>();
  cmd.type = WMTRenderCommandSetViewport;
  cmd.viewport = viewport;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setDepthStencilState(WMT::DepthStencilState dsso) {
  auto &cmd = ctx.encodeRenderCommand<wmtcmd_render_setdepthstencilstate>();
  cmd.type = WMTRenderCommandSetDepthStencilState;
  cmd.depth_stencil_state = dsso;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setScissorRect(WMTScissorRect rect) {
  auto &cmd = ctx.encodeRenderCommand<wmtcmd_render_setscissorrect>();
  cmd.type = WMTRenderCommandSetScissorRect;
  cmd.scissor_rect = rect;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::setStencilReference(uint8_t stencil_ref) {
  auto &cmd = ctx.encodeRenderCommand<wmtcmd_render_setstencilref>();
  cmd.type = WMTRenderCommandSetStencilRef;
  cmd.stencil_ref = stencil_ref;
}

template <>
void *
SimpleCommandContext<ArgumentEncodingContext>::setFragmentBytes(uint32_t index, uint32_t length) {
  auto &setmeta = ctx.encodeRenderCommand<wmtcmd_render_setbytes>();
  setmeta.type = WMTRenderCommandSetFragmentBytes;
  void *temp = ctx.allocate_cpu_heap(length, 16);
  setmeta.bytes.set(temp);
  setmeta.length = length;
  setmeta.index = index;
  return temp;
}

template <>
void
SimpleCommandContext<ArgumentEncodingContext>::draw(
    WMTPrimitiveType primitive, uint32_t vertex_start, uint32_t vertex_count, int32_t base_instance,
    uint32_t instance_count
) {
  auto &draw = ctx.encodeRenderCommand<wmtcmd_render_draw>();
  draw.type = WMTRenderCommandDraw;
  draw.primitive_type = primitive;
  draw.vertex_start = vertex_start;
  draw.vertex_count = vertex_count;
  draw.base_instance = base_instance;
  draw.instance_count = instance_count;
}

} // namespace dxmt
