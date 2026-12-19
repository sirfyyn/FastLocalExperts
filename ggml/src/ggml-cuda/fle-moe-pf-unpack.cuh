#pragma once
// fle-moe-pf-unpack.cuh - FLE_MOE_PF building block (Marble Prefill2, 15.12.2026).
//
// The planned prefill expert kernel reads the raw GGUF super-blocks (256 values per weight row) in place and unpacks one
// k32 sub-block straight into the int8 words of an mma.m16n8k32.s8 A fragment, without a shared-memory tile of unpacked
// values and without repacking the model. This header holds that unpacking for the expert types we ship (Q4_K, Q5_K, Q6_K,
// IQ4_XS, Q8_0) as plain functions for host and device, so the CPU test (tests/test-fle-moe-pf-unpack.cpp) checks them:
//
//   dequant value k of sub-block s  ==  scale(s, k) * q[k] - min(s)        (bit-identical to ggml's dequantize_row_*)
//
// with q[k] the int8 from fle_pf_word, scale(s, k) = sc0 for k < 16 and sc1 for k >= 16 (they differ only for Q6_K, whose
// scales cover 16 values), min(s) = 0 except for Q4_K/Q5_K. The kernel then forms per sub-block and token
//   sc * d_a * sum_k(q_w*q_a)  -  min * s_a          (q8_1 activations: d_a, s_a = d_a*sum(q_a), as MMQ's vec_dot)
// so the integer products are exact and only the float summation order may differ from MMQ (KLD gate, not byte-equal).
//
// Byte offsets inside a super-block (all even, so 16-bit loads are aligned for every block of every type):
//   Q4_K   144 B: d @0, dmin @2, scales[12] @4, qs[128] @16
//   Q5_K   176 B: d @0, dmin @2, scales[12] @4, qh[32] @16, qs[128] @48
//   Q6_K   210 B: ql[128] @0, qh[64] @128, scales int8[16] @192, d @208
//   IQ4_XS 136 B: d @0, scales_h u16 @2, scales_l[4] @4, qs[128] @8
//   Q8_0   8 x 34 B per 256 values: d @0, qs[32] @2 (sub-block s = block s)

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define FLE_PF_HD __host__ __device__ __forceinline__
#else
#define FLE_PF_HD static inline
#endif

enum fle_pf_type : int {
    FLE_PF_Q4_K   = 0,
    FLE_PF_Q5_K   = 1,
    FLE_PF_Q6_K   = 2,
    FLE_PF_IQ4_XS = 3,
    FLE_PF_Q8_0   = 4,
};

// bytes per 256 weights
FLE_PF_HD int fle_pf_sb_bytes(int type) {
    return type == FLE_PF_Q4_K ? 144 : type == FLE_PF_Q5_K ? 176 : type == FLE_PF_Q6_K ? 210 : type == FLE_PF_IQ4_XS ? 136 : 272;
}

FLE_PF_HD uint32_t fle_pf_u32(const uint8_t * p) {
    const uint16_t * h = (const uint16_t *) p;
    return (uint32_t) h[0] | ((uint32_t) h[1] << 16);
}

FLE_PF_HD float fle_pf_f16(const uint8_t * p) {
    const uint16_t h = *(const uint16_t *) p;
#if defined(__CUDACC__)
    return __half2float(__ushort_as_half(h));
#else
    // IEEE binary16 -> binary32, exact (normal, subnormal, inf/nan)
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    uint32_t       exp  = (h >> 10) & 0x1f;
    uint32_t       man  = h & 0x3ff;
    uint32_t       bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400) == 0) {
                man <<= 1;
                --exp;
            }
            bits = sign | (exp << 23) | ((man & 0x3ff) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000 | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    union { uint32_t u; float f; } c = { bits };
    return c.f;
#endif
}

// 6-bit scale and min j (0..7) of Q4_K/Q5_K, as ggml's get_scale_min_k4
FLE_PF_HD void fle_pf_scale_min_k4(int j, const uint8_t * q, int & sc, int & m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

FLE_PF_HD int8_t fle_pf_iq4nl(int i) {
    // kvalues_iq4nl of ggml-common.h
    const int8_t v[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    return v[i];
}

// The four int8 weights k = 4w .. 4w+3 (w = 0..7) of sub-block s (0..7, values 32s .. 32s+31) of super-block sb,
// packed little-endian into one int32 as an mma A register expects them.
FLE_PF_HD uint32_t fle_pf_word(int type, const uint8_t * sb, int s, int w) {
    switch (type) {
        case FLE_PF_Q4_K: {
            const uint32_t q = fle_pf_u32(sb + 16 + 32*(s/2) + 4*w);
            return (q >> (4*(s%2))) & 0x0F0F0F0F;
        }
        case FLE_PF_Q5_K: {
            const uint32_t lo = (fle_pf_u32(sb + 48 + 32*(s/2) + 4*w) >> (4*(s%2))) & 0x0F0F0F0F;
            const uint32_t hi = ((fle_pf_u32(sb + 16 + 4*w) >> s) & 0x01010101) << 4;   // qh bit 2*(s/2) + s%2 == s
            return lo | hi;
        }
        case FLE_PF_Q6_K: {
            const int n = s/4, j = s%4;    // 128-value half, quarter
            const uint32_t lo = (fle_pf_u32(sb + 64*n + 32*(j%2) + 4*w) >> (4*(j/2))) & 0x0F0F0F0F;
            const uint32_t hi = ((fle_pf_u32(sb + 128 + 32*n + 4*w) >> (2*j)) & 0x03030303) << 4;
            const uint32_t v  = lo | hi;   // 0..63 per byte, minus 32 without borrow between bytes
            return ((v | 0x80808080) - 0x20202020) ^ 0x80808080;
        }
        case FLE_PF_IQ4_XS: {
            const uint32_t q = fle_pf_u32(sb + 8 + 16*s + 4*(w%4)) >> (4*(w/4));
            uint32_t r = 0;
            for (int b = 0; b < 4; ++b) {
                r |= (uint32_t) (uint8_t) fle_pf_iq4nl((q >> (8*b)) & 0xF) << (8*b);
            }
            return r;
        }
        default: { // FLE_PF_Q8_0
            return fle_pf_u32(sb + 34*s + 2 + 4*w);
        }
    }
}

// float scales of sub-block s: sc0 for k < 16, sc1 for k >= 16, and the min (0 for the symmetric types)
FLE_PF_HD void fle_pf_scale(int type, const uint8_t * sb, int s, float & sc0, float & sc1, float & mn) {
    switch (type) {
        case FLE_PF_Q4_K:
        case FLE_PF_Q5_K: {
            int sc, m;
            fle_pf_scale_min_k4(s, sb + 4, sc, m);
            sc0 = sc1 = fle_pf_f16(sb) * sc;
            mn  = fle_pf_f16(sb + 2) * m;
        } break;
        case FLE_PF_Q6_K: {
            const float d = fle_pf_f16(sb + 208);
            const int8_t * sc = (const int8_t *) (sb + 192);
            const int n = s/4, j = s%4;
            sc0 = d * sc[8*n + 2*j + 0];
            sc1 = d * sc[8*n + 2*j + 1];
            mn  = 0.0f;
        } break;
        case FLE_PF_IQ4_XS: {
            const uint16_t sh = *(const uint16_t *) (sb + 2);
            const int ls = ((sb[4 + s/2] >> (4*(s%2))) & 0xf) | (((sh >> (2*s)) & 3) << 4);
            sc0 = sc1 = fle_pf_f16(sb) * (ls - 32);
            mn  = 0.0f;
        } break;
        default: { // FLE_PF_Q8_0
            sc0 = sc1 = fle_pf_f16(sb + 34*s);
            mn  = 0.0f;
        } break;
    }
}

// The A fragment of mma.m16n8k32.row.col.s8 for one lane (PTX ISA, "Matrix Fragments for mma.m16n8k32"): a[0] row lane/4,
// k 4*(lane%4)..+3; a[1] row lane/4 + 8, same k; a[2] row lane/4, k 16 + 4*(lane%4)..+3; a[3] row lane/4 + 8, k 16 + ...
// row0/row8: the super-blocks of weight rows lane/4 and lane/4 + 8 of the tile at the same k.
FLE_PF_HD void fle_pf_frag_a(int type, const uint8_t * row0, const uint8_t * row8, int s, int lane, uint32_t a[4]) {
    const int t = lane % 4;
    a[0] = fle_pf_word(type, row0, s, t);
    a[1] = fle_pf_word(type, row8, s, t);
    a[2] = fle_pf_word(type, row0, s, 4 + t);
    a[3] = fle_pf_word(type, row8, s, 4 + t);
}
