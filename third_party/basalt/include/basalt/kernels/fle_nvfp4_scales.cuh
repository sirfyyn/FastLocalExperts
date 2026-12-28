// fle_nvfp4_scales.cuh - FLE code (MIT like the rest of FLE): where a kernel finds an NVFP4 expert's FP32 matrix scales.
//
// Basalt keeps an expert as one blob [gate | up | down | {s_gate, s_up, s_down, 0}] and reads the scales from the 16 bytes at its end.  FLE keeps
// ggml's three stacked tensors (blk.N.ffn_{gate,up,down}_exps.weight, type NVFP4) without such a tail; the scales are F32 tensors of their own
// (blk.N.ffn_{gate,up,down}_exps.scale, 256 values each).  The weight builder joins them to one device table [expert][4] per layer
// (NativeExpertLayout::nv_scale), and the expert id comes back out of the group pointer: grp_ptr[g] = g_base + e * g_stride.
#pragma once

#include "basalt/kernels/iq_kernels.hpp"

#include <cstdint>

namespace basalt::kernels {

/// The FP32 scales {gate, up, down, 0} of the NVFP4 expert whose gate rows are at `blob`.  With FLE's table the division is a 32-bit one: a
/// layer's gate tensor is smaller than 4 GiB (Weights::build_experts_nvfp4 checks it), and one division a work item costs nothing measurable.
__device__ __forceinline__ const float* nvfp4_expert_scales(const void* blob, const NativeExpertLayout& L) {
    if (L.nv_scale != nullptr) {
        const uint32_t off = (uint32_t) ((uint64_t) reinterpret_cast<uintptr_t>(blob) - L.g_base);
        return L.nv_scale + 4 * (size_t) (off / (uint32_t) L.g_stride);
    }
    return reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(blob) + L.bytes - 16);   // Basalt's blob: the tail
}

}  // namespace basalt::kernels
