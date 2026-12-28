// src/models/qwen4exp/kernels/fle_fp4_rows.cuh - FLE code (MIT like the rest of FLE): NVFP4 rows (fle_fp4_rows.hpp) against q8_1 inputs, as one more type of dense_tc.cu's
// half_sb_terms.  Included after dense_tc.cu in the same translation unit.
//
// The weights enter as 2 x E2M1, whole numbers in int8 (0, 1, 2, 3, 4, 6, 8, 12 and their negatives), so the dot of 16 weights with 16 input codes is exact, and the group's scale
// enters as UE4M3 / 2.  A 32-value block is two m16n8k16 products, one a group.
#pragma once

#include "basalt/kernels/fle_fp4_rows.hpp"

#include <type_traits>

namespace basalt::kernels {
namespace {

template<> struct Fmt<kFleFp4Row> { static constexpr int SB = kFp4RowSb; };
static_assert(sb_bytes(kFleFp4Row) == kFp4RowSb, "dense_tc.cu's sb_bytes knows the NVFP4 rows");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// half of the UE4M3 value in byte K of w.  The byte's exponent and mantissa bits land in an FP32 of exponent e (biased), i.e. 2^(e - 127) (1 + m / 8), or for e = 0 the subnormal
// m / 8 x 2^-126: times 2^119 both are half of UE4M3's 2^(e - 7) (1 + m / 8) and m / 512.  Needs subnormal inputs of a multiplication: this file is built without -ftz.
template <int K>
__device__ __forceinline__ float ue4m3_halb(uint32_t w) {
    uint32_t b;
    if constexpr (K == 0) b = (w & 0x7fu) << 20;
    else if constexpr (K == 1) b = (w << 12) & 0x07f00000u;
    else if constexpr (K == 2) b = (w << 4) & 0x07f00000u;
    else b = (w >> 4) & 0x07f00000u;
    return __uint_as_float(b) * 0x1p119f;
}

template<>
__device__ __forceinline__ void half_sb_terms<kFleFp4Row>(float (&acc)[4], const uint8_t* const (&p)[2], int n, int t, const XFrag& x, uint32_t, uint32_t, uint32_t, uint32_t,
                                                          const uint32_t*) {
    // 2 x E2M1 of the codes 0..3, 4..7, 8..11, 12..15 as int8
    constexpr uint32_t t0 = 0x03020100u, t1 = 0x0c080604u, t2 = 0xfdfeff00u, t3 = 0xf4f8fafcu;
    uint32_t qw[2][4], sw[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) qw[h][i] = ld32(p[h] + 16 + 16 * (4 * n + i) + 4 * t);   // values 4t.. and 16 + 4t.. of block 4n + i
        sw[h][0] = ld32(p[h] + 8 * n);                                                      // the scales of the half's eight groups
        sw[h][1] = ld32(p[h] + 8 * n + 4);
    }
    const auto block = [&](auto I) {
        constexpr int i = decltype(I)::value;
        uint32_t lo[2], hi[2];
        float s0[2], s1[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint2 v = iq4_lookup(qw[h][i], t0, t1, t2, t3);
            lo[h] = v.x;
            hi[h] = v.y;
            s0[h] = ue4m3_halb<2 * (i & 1)>(sw[h][i >> 1]);
            s1[h] = ue4m3_halb<2 * (i & 1) + 1>(sw[h][i >> 1]);
        }
        int e0[4], e1[4];
        mma_k16(e0, lo[0], lo[1], x.b0[i]);
        mma_k16(e1, hi[0], hi[1], x.b1[i]);
#pragma unroll
        for (int q = 0; q < 4; ++q)
            acc[q] = fmaf(x.d8[i][q & 1], fmaf(s1[q >> 1], (float) e1[q], __fmul_rn(s0[q >> 1], (float) e0[q])), acc[q]);
    };
    block(std::integral_constant<int, 0>());
    block(std::integral_constant<int, 1>());
    block(std::integral_constant<int, 2>());
    block(std::integral_constant<int, 3>());
}
#endif

}  // namespace
}  // namespace basalt::kernels
