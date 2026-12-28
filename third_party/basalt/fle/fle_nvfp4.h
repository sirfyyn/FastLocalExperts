// fle_nvfp4.h - FLE code (MIT like the rest of FLE), fp4 variant: the routed experts in NVFP4 (ggml type 40) in the decode window.
//
// Weights: Weights::build_experts_nvfp4 (fle_nvfp4.cu) takes FLE's three stacked tensors in place and builds the scale table [256][4] from
// blk.N.ffn_{gate,up,down}_exps.scale (missing = 1.0).  Decode: nvfp4_window runs Basalt's tensor-core tiles (moe_tile.cu, sm_120a) on the
// window's plan; the older way K::native_expert_grouped (int8 activations) stays and reads the same table.
//
// Second weight terms (tensors .rest2, bau4/FORMAT.md, fle_fp4_rest.hpp): two more bits a weight for the experts that have them.  The tiles and the
// prompt kernels read them; the int8 kernels (TILES=0, FLE_BASALT_PROMPT_FP4=2) and FLE's own graph compute with the first term alone.
//
// Environment:
//   FLE_BASALT_NVFP4_REST   1 (default): every second term in the file; 0: none; a list = only those: layers and ranges, with d: (down) or gu: (gate
//                           and up) before an item for one of the two ("d:0-39,gu:30-39", "4,7,20-25"; layer 1 alone is "1-1")
//   FLE_BASALT_NVFP4_TILES  1 (default): the tiles; 0: K::native_expert_grouped
//   FLE_BASALT_NVFP4_FORM   0 (default): Basalt's tile shapes for discrete cards; 1: its shapes for few SMs; 2: gate/up always from the FP32 rows.
//                           The same bits from all three, only the speed differs (to be measured on the card)
//   FLE_BASALT_NVFP4_PDL    1 (default): with FLE_BASALT_PDL, the tile launches overlap each other, the first one waits for the router's plan;
//                           2: the first one overlaps too; 0: plain launches
//   FLE_BASALT_NVFP4_CHECK  N > 0: the first N windows a layer runs outside graph capture are checked against a host computation in double
//                           (relative RMS error per checked pair on stderr); for tests, slow
#pragma once

#include <cstdint>

#include "fle_weights.h"

namespace fle_basalt {

constexpr int kNVFP4 = 40;   ///< GGML_TYPE_NVFP4

/// Whether this layer's experts take the tiles (NVFP4 weights and the switch on)
bool nvfp4_tiles(const Experts& E);

/// The experts of a decode window of T rows on the tiles.  ptr .. tok: the window's plan (resident_plan); x: the normed rows [T][2048] (FP32);
/// xh: scratch, T * 4096 bytes; h: scratch, T * 8 * 1024 bytes; parts [T * 8][2048] (FP32), the pair p = t * 8 + k
void nvfp4_window(const Layer& L, const unsigned long long* ptr, const int32_t* start, const int32_t* n_groups, const int32_t* dst, const int32_t* tok,
                  int T, const float* x, void* xh, void* h, float* parts, bool pdl, void* stream);

/// FLE_BASALT_NVFP4_CHECK: `parts` of the window just launched against a host computation (whichever way filled it); nothing without the switch
void nvfp4_check(const Layer& L, const unsigned long long* ptr, const int32_t* start, const int32_t* n_groups, const int32_t* dst, const int32_t* tok,
                 int T, const float* x, const float* parts, void* stream);

}  // namespace fle_basalt
