// Adapted from Basalt include/basalt/kernels/moe_ffn.hpp @ 3f19e3dc1 (main, 25 Dec 2026) (MIT, Copyright (c) 2026 Jesús Gulfo).
// FLE changes (fp4 variant): only the decode window's tile launches are kept (the dense stack's router, top_k, group and combine and the peer
// tier's launches are not part of this build); Experts takes FLE's stacked layout (`layout`) instead of a blob table; NVFP4 only.
// include/basalt/kernels/moe_ffn.hpp - the routed-expert FFN of a dense-stack layer: a softmax router picks `n_used` of
// `n_expert` SwiGLU experts per token, a shared expert (an ordinary FFN the caller runs) is gated by a sigmoid, and the
// layer's output joins the BF16 residual.
//
// NVFP4 blocks: 64 values in 36 bytes, four UE4M3 group scales, then 32 code bytes where group s keeps value j in the low
// nibble of byte 8 s + j and value j + 8 in the high one; gate and up are [ff][hidden] rows, down [hidden][ff].  Every matrix
// has one FP32 scale on its output.  Rows are tokens, FP32 unless said.
#pragma once

#include "basalt/kernels/fle_fp4_rest.hpp"   // FLE

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
struct NativeExpertLayout;
}

namespace basalt::kernels::moe {

/// The expert tables of one layer.  FLE: `layout` describes the three stacked tensors (up_off and down_off are the distances
/// from the gate tensor to the other two, d_delta is 0, nv_scale the scale table); a plan's ptr[g] is the group's gate rows.
struct Experts {
    int n_expert = 0, hidden = 0, ff = 0;
    int type = 40;
    const NativeExpertLayout* layout = nullptr;
    const rest::Rest* rest = nullptr;   ///< FLE: the experts' second weight terms (fle_fp4_rest.hpp); nullptr: today's kernels
};

/// A decode window's experts on tensor cores (FP32 accumulation; kernels/cuda/expert_tile.cuh, expert_tma.cuh), hidden 2048
/// and width 512: the normed rows x [rows][hidden] (FP32), the window plan's groups (resident_plan: each expert's gate address),
/// then h [entry][ff] (at xh_pos) and y [pair][hidden] (FP32, the pair p = t * n_used + k).
/// NVFP4 is W4A16 with f16 activations (x is written to xh [rows][hidden] as f16 at xt::xh_pos, or rounded to f16 on the
/// fly for the smallest windows; moe_tile.cu) and an f16 h.  A pair's sums are the same at any pair count, tile shape or
/// company.
struct TilePlan {
    const unsigned long long* ptr = nullptr;
    const int32_t* start = nullptr;
    const int32_t* n_groups = nullptr;
    const int32_t* dst = nullptr;
    const int32_t* tok = nullptr;
    int pairs = 0;
};
/// FLE: the tile shapes a call takes.  kFormDiscrete: Basalt main's choice for discrete cards; kFormCompact: its choice for
/// cards of few SMs; kFormStream: gate/up always from the FP32 rows (no rows kernel), as Basalt v0.10 did below 256 pairs.
/// Every form gives an entry the same bits; which one is fastest depends on the card's SM count.
enum TileForm { kFormDiscrete = 0, kFormCompact = 1, kFormStream = 2 };
void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream,
                  int form = kFormDiscrete);
void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream, int form = kFormDiscrete);

}  // namespace basalt::kernels::moe
