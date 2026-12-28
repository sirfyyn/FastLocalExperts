// include/basalt/prefill/fp8_rows.cuh - FLE code (MIT like the rest of FLE): the routed experts' output rows of the prompt path as E4M3 codes with one scale
// byte per 32 values (FLE_BASALT_PROMPT_D8), written by the down kernels (src/prefill/moe_fp4_tma.cuh), read by the hyper-connection kernels
// (src/models/qwen4exp/prefill/kernels_body_hc.inc).
//
// The scale is a power of two, 2^k with 32 values' largest magnitude in (224, 448] 2^k (448: E4M3's largest number), so scaling itself never rounds; the byte s
// holds k + 247.  Read back, a code's seven magnitude bits stand in an FP32 number's exponent and mantissa (bits 20..26): that number is the code's value times
// 2^-120, subnormal codes included, and the FP32 number with exponent field s is the scale times 2^120.  So a weighted sum reads
//   fmaf(weight * scale(s), small(code), sum)
// with no conversion instruction and no rounding before the sum's.  (No file that uses this may be built with flushed FP32 subnormals, --use_fast_math / -ftz=true.)
// Bounds: magnitudes above 57,344 = 448 x 2^7 saturate there (the FP16 rows of the same chain end at 65,504).  An infinity or a NaN among the 32 values gives s = 255,
// which reads back as infinity or NaN for all 32: it cannot pass as a number.
#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::prefill::fp8r {

constexpr int kGroup = 32;   // values a scale byte covers

/// The bits of |v|: ordered as unsigned integers like the magnitudes, an infinity and then the NaNs above every number
__device__ __forceinline__ uint32_t mag_bits(float v) { return __float_as_uint(v) & 0x7fffffffu; }
/// The scale byte of values whose largest mag_bits is m
__device__ __forceinline__ uint32_t scale_byte(uint32_t m) {
    if (m >= 0x7f800000u) return 255u;
    const uint32_t e = (__float_as_uint(__uint_as_float(m) * (1.0f / 448.0f)) + 0x7fffffu) >> 23;   // the exponent field of the power of two at or above m / 448
    return (e < 134u ? e : 134u) + 120u;
}
/// What a value is multiplied by before it is rounded to E4M3: 2^(247 - s)
__device__ __forceinline__ float inv(uint32_t s) { return __uint_as_float((374u - s) << 23); }
/// Two codes, value a in the low byte
__device__ __forceinline__ uint32_t code2(float a, float b, float iv) {
    return (uint32_t) __nv_cvt_float2_to_fp8x2(make_float2(a * iv, b * iv), __NV_SATFINITE, __NV_E4M3);
}
/// The scale times 2^120
__device__ __forceinline__ float scale(uint32_t s) { return __uint_as_float(s << 23); }
/// The value of the code in the low byte of c, times 2^-120
__device__ __forceinline__ float small(uint32_t c) { return __uint_as_float(((c & 0x7fu) << 20) | ((c & 0x80u) << 24)); }

}  // namespace basalt::prefill::fp8r
