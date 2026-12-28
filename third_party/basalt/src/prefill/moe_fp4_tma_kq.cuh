// FLE code after Basalt src/prefill/moe_fp4_tma.cuh @ cad2bacd (v0.10.0) (Apache-2.0 sections: Infernix / ninfer, see THIRD_PARTY_LICENSES; the rest MIT,
// Copyright (c) 2026 Jesús Gulfo): the prompt's Q4_K / Q5_K experts on the FP4 tensor cores (basalt/prefill/moe_fp4_kq.hpp).
// ===== BEGIN Apache-2.0 section (Infernix grouped NVFP4 GEMM, ninfer NVFP4 expert TMA kernels, via Basalt) =====
// src/prefill/moe_fp4_tma_kq.cuh - moe_fp4_tma.cuh's schedule (a producer warp beside eight consumers, two stages, the weight tile by TMA, persistent
// blocks) over ggml's Q4_K and Q5_K rows as they lie in FLE's stacked tensors, on the card or in a ring slot.  One super-block (256 values, 144 / 176
// bytes) is one TMA stage.
//
// The split.  A K-quant sub-block (32 values) is w = a q + b, a = d sc, b = -dmin m, q = 0 .. 15 (31).  With s1 the UE4M3 rounding of its largest possible
// |w| (at q = 0 or the last code, so known from the header) over 6:
//     y = w / s1, term 1 = E2M1(y), r = y - term 1;     s2 = UE4M3(max |r| of 16 values * s1 / 6), term 2 = E2M1(r s1 / s2)
// in FP16 pairs, whose conversions to and from E2M1 / E4M3 are single instructions on sm_120a.  Against the file's own values that is an error of 0.89 to
// 0.92 % (computed on the CPU on experts of the 32 GB file, kquant-sim.py; the file against BF16: 3.7 to 8.4 %).
//
// Where it runs.  A consumer warp owns 16 weight rows of the tile (gate/up: 8 features, their gate and up rows; down: 16) and multiplies them with every
// token of the block, where the NVFP4 kernels give a warp a few tokens and more rows.  So each weight is split once a tile, by the four lanes whose MMA
// operands hold it, straight into the operand registers: no second copy of the tile in shared memory, no barrier between the split and the products, and no
// warp idles when an expert has few tokens.
//
// The products.  Activations are always two FP4 terms (about 8 bits).  Computed: term 1 x both activation terms, term 2 x the first; term 2 x the second,
// two roundings' leftovers multiplied, only with `products` 4.
#pragma once

#include "basalt/prefill/moe_fp4_kq.hpp"
#include "moe_fp4_tma.cuh"
#include "moe_fp4_tma_rest.cuh"   // encode_bytes

#include <cuda_fp16.h>

namespace basalt::prefill::fp4 {
namespace {
namespace tma {

template <bool GATE, int WT> struct KqShape {
    static_assert(WT == kKqQ4 || WT == kKqQ5, "Q4_K or Q5_K rows");
    static constexpr int sb = WT == kKqQ5 ? 176 : 144;            // bytes of a super-block: d, dmin, 12 scale bytes, (32 bytes of high bits,) 128 code bytes
    static constexpr int hdr = WT == kKqQ5 ? 48 : 16;
    static constexpr float top = WT == kKqQ5 ? 31.0f : 15.0f;
    static constexpr int bt = GATE && WT == kKqQ4 ? kGateTiles : 2;   // 64-token tiles a block: three only fit beside Q4_K's gate and up rows
    static constexpr int kCols = bt * kTileTokens;
    static constexpr int kAStageBytes = 2 * bt * kAStage;         // [activation term][token tile][4608], 128 columns
    static constexpr int features = GATE ? 64 : 128, branches = GATE ? 2 : 1;
    static constexpr int warps = 8, threads = (warps + 1) * 32;
    static constexpr int warp_feat = features / warps, nt = warp_feat / 8, mt = kCols / 16;
    static constexpr int b_bytes = branches * features * sb;
    static constexpr int s_bytes = GATE ? kCols * 16 : 0;
    static constexpr int stage = kAStageBytes + b_bytes + s_bytes;
    static constexpr int epi_stride = warp_feat + 4;
    static constexpr int epi = GATE ? 0 : 16 * epi_stride * warps * (int) sizeof(float);
    static constexpr int smem = kStages * stage + epi + 2 * kStages * 8;
    static_assert(b_bytes % 128 == 0 && stage % 16 == 0 && mt % 2 == 0, "layout");
};

struct KqArgs {
    float unit, inv;   // the weights' unit (kKqUnit) and its inverse
    int products;      // 3; 4: term 2 x activation term 2 as well; 1 (timing only): term 1 x activation term 1 alone
};

__device__ __forceinline__ __half2 kq_h2(uint32_t v) { return *reinterpret_cast<const __half2*>(&v); }
__device__ __forceinline__ uint32_t kq_u(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
// FP16 pair (low half first) -> E2M1 pair (low nibble first), nearest even, saturating at 6, and back; the same for E4M3.  PTX takes an .f16x2 source for these
// from ISA version 9.1, CUDA 13.1, on (PTX ISA, cvt: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html); before that the pair goes through FP32, the same codes
#if (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1)) && !defined(FLE_KQ_CVT_F32)
__device__ __forceinline__ uint32_t to_e2m1x2(__half2 v) {
    unsigned short c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f16x2 t, %1; cvt.u16.u8 %0, t; }" : "=h"(c) : "r"(kq_u(v)));
    return c;
}
__device__ __forceinline__ uint32_t to_e4m3x2(__half2 v) {
    unsigned short c;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(c) : "r"(kq_u(v)));
    return c;
}
#else
__device__ __forceinline__ uint32_t to_e2m1x2(__half2 v) {
    unsigned short c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u16.u8 %0, t; }" : "=h"(c) : "f"(__high2float(v)), "f"(__low2float(v)));
    return c;
}
__device__ __forceinline__ uint32_t to_e4m3x2(__half2 v) {
    unsigned short c;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(c) : "f"(__high2float(v)), "f"(__low2float(v)));
    return c;
}
#endif
__device__ __forceinline__ __half2 from_e2m1x2(uint32_t c) {
    uint32_t v;
    asm("{ .reg .b8 t; cvt.u8.u16 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(v) : "h"((unsigned short) c));
    return kq_h2(v);
}
__device__ __forceinline__ uint32_t to_e4m3x2(float lo, float hi) {
    unsigned short c;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(c) : "f"(hi), "f"(lo));
    return c;
}
__device__ __forceinline__ __half2 from_e4m3x2(uint32_t c) {
    uint32_t v;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(v) : "h"((unsigned short) c));
    return kq_h2(v);
}
__device__ __forceinline__ __half2 kq_both(float x) { return __floats2half2_rn(x, x); }
__device__ __forceinline__ float kq_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// What a lane needs of the header of a row's super-block for its half `half` (sub-blocks 4 half ..): d and -dmin in the unit, with the offsets that take
// 2^23 off again, the four scales and mins a byte each, and (Q5_K) the high-bit words of the lane's values
struct KqHead {
    float d, d0, m, m0;
    uint32_t sc, mn, qh[2];
};
template <int WT> __device__ __forceinline__ void kq_head(KqHead& h, const uint8_t* p, int half, int at, float inv) {
    const uint32_t* const w = reinterpret_cast<const uint32_t*>(p);
    const __half2 dd = kq_h2(w[0]);
    h.d = __low2float(dd) * inv;
    h.m = __high2float(dd) * -inv;
    h.d0 = h.d * -8388608.0f;
    h.m0 = h.m * -8388608.0f;
    const uint32_t u0 = w[1], u1 = w[2], u2 = w[3];
    // ggml's packing: bytes 0-3 / 4-7 the low six bits of scales / mins 0-3, their top two bits those of 4-7, bytes 8-11 the low nibbles (scale | min << 4)
    h.sc = half ? (u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u) : u0 & 0x3F3F3F3Fu;
    h.mn = half ? ((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u) : u1 & 0x3F3F3F3Fu;
    if constexpr (WT == kKqQ5) {
        h.qh[0] = *reinterpret_cast<const uint32_t*>(p + 16 + at) >> (4 * half);
        h.qh[1] = *reinterpret_cast<const uint32_t*>(p + 24 + at) >> (4 * half);
    }
}

// The lane's operands for 64 values of a row: the K-quant sub-blocks 2 hh and 2 hh + 1 of the header's half, whose codes lie in the low and the high
// nibbles of the same 32 bytes.  Lane tig holds values at .. at + 3 and at + 8 .. at + 11 of both, at = 16 (tig / 2) + 4 (tig % 2): two E2M1 words a term.
// q: the lane's first code byte.  o: {codes of values 0-31, codes of 32-63, the four scale bytes} of term 1, then of term 2.
template <int WT> __device__ __forceinline__ void kq_split(const KqHead& h, const uint8_t* q, int hh, int tig, unsigned (&o)[6]) {
    const uint32_t wa = *reinterpret_cast<const uint32_t*>(q), wc = *reinterpret_cast<const uint32_t*>(q + 8);
    float a[2], b[2], t[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {   // byte 2 hh + i of the scales as 2^23 + scale, then d (2^23 + scale) - d 2^23 in one exact step
        const uint32_t sel = 0x7440u | (uint32_t) (2 * hh + i);
        a[i] = __fmaf_rn(__int_as_float((int) __byte_perm(h.sc, 0x4B000000u, sel)), h.d, h.d0);
        b[i] = __fmaf_rn(__int_as_float((int) __byte_perm(h.mn, 0x4B000000u, sel)), h.m, h.m0);
        t[i] = fmaxf(fabsf(b[i]), fabsf(__fmaf_rn(a[i], KqShape<true, WT>::top, b[i]))) * (1.0f / 6.0f);
    }
    const uint32_t s1 = to_e4m3x2(t[0], t[1]);
    const __half2 v1 = from_e4m3x2(s1);
    const float f1[2] = {__low2float(v1), __high2float(v1)};
    __half2 r[2][4], mx[2];
    uint32_t c1[2] = {0, 0}, c2[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint32_t lo = (i ? wa >> 4 : wa) & 0x0F0F0F0Fu, hi = (i ? wc >> 4 : wc) & 0x0F0F0F0Fu;
        if constexpr (WT == kKqQ5) {
            lo |= ((h.qh[0] >> (2 * hh + i)) & 0x01010101u) << 4;
            hi |= ((h.qh[1] >> (2 * hh + i)) & 0x01010101u) << 4;
        }
        const float inv = kq_rcp(fmaxf(f1[i], 0x1p-9f));   // (a scale that rounds to 0 leaves finite values behind; both its terms are 0)
        const __half2 A = kq_both(a[i] * inv), B = kq_both(b[i] * inv);
        const uint32_t p[2] = {__byte_perm(lo, hi, 0x5140), __byte_perm(lo, hi, 0x7362)};   // values (j, j + 8), (j + 1, j + 9); (j + 2, ..), (j + 3, ..)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 n = kq_h2(__byte_perm(p[k >> 1], 0x64646464u, (k & 1) ? 0x4342u : 0x4140u));   // 1024 + code
            const __half2 y = __hfma2(__hsub2(n, kq_h2(0x64006400u)), A, B);
            const uint32_t c = to_e2m1x2(y);
            c1[i] |= c << (8 * k);
            r[i][k] = __hsub2(y, from_e2m1x2(c));
            const __half2 m = __habs2(r[i][k]);
            mx[i] = k == 0 ? m : __hmax2(mx[i], m);
        }
    }
    // the largest leftover of 16 values: two lanes hold them, both sub-blocks travel together
    __half2 m2 = __hmax2(kq_h2(__byte_perm(kq_u(mx[0]), kq_u(mx[1]), 0x5410)), kq_h2(__byte_perm(kq_u(mx[0]), kq_u(mx[1]), 0x7632)));
    m2 = __hmax2(m2, kq_h2(__shfl_xor_sync(0xffffffffu, kq_u(m2), 1)));
    const uint32_t s2 = to_e4m3x2(__hmul2(m2, __hmul2(v1, kq_h2(0x31553155u))));   // (0x3155: 1 / 6)
    const __half2 v2 = from_e4m3x2(s2);
    const float f2[2] = {__low2float(v2), __high2float(v2)};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const __half2 rho = kq_both(f1[i] * kq_rcp(f2[i]));   // (scale 0: any code, times 0)
#pragma unroll
        for (int k = 0; k < 4; ++k) c2[i] |= to_e2m1x2(__hmul2(r[i][k], rho)) << (8 * k);
    }
    const uint32_t s2o = __shfl_xor_sync(0xffffffffu, s2, 2);   // the scales of the other 16 values of both sub-blocks
    o[0] = c1[0];
    o[1] = c1[1];
    o[2] = __byte_perm(s1, 0u, 0x1100);
    o[3] = c2[0];
    o[4] = c2[1];
    o[5] = tig < 2 ? __byte_perm(s2, s2o, 0x5140) : __byte_perm(s2o, s2, 0x5140);
}

template <bool GATE, int WT>
__global__ __launch_bounds__(KqShape<GATE, WT>::threads, 1) void kernel_kq(const __grid_constant__ Maps maps, const __grid_constant__ Args a,
                                                                           const __grid_constant__ KqArgs ka) {
    using S = KqShape<GATE, WT>;
    const int row_tiles = a.rows / S::features;
    const int32_t* const bo = S::bt == kGateTiles ? a.blk_gate : a.blk_off;
    const int b0 = bo[0];
    const int tasks = (bo[a.n] - b0) * row_tiles;
    if ((int) blockIdx.x >= tasks) return;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + kStages * S::stage + S::epi);
    uint64_t* empty = full + kStages;
    const int steps = a.k / kStep * 2;   // a stage is 128 columns of both activation terms; the weights of 256 columns come with every second one
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(full + s, 33);   // the producer's 32 cp.async arrivals and the TMA bytes' arrival
            mbar_init(empty + s, S::warps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // task -> expert j, its block tp, the row tile rb (row tiles of one block run together: they share its activations)
    auto job = [&](int task, int& j, int& tp, int& rb) {
        const int y = b0 + task / row_tiles;
        rb = task % row_tiles;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bo[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - bo[lo];
    };
    const size_t tile_stride = (size_t) (a.k / kKTile * 2) * kAStage;

    if (warp == 0) {   // producer (moe_fp4_tma.cuh's for two activation terms)
        int step = 0;
        for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
            int j, tp, rb;
            job(task, j, tp, rb);
            const int row0 = a.bounds[j], cnt = a.bounds[j + 1] - row0, first = tp * S::kCols;
            const int ntiles = min(S::bt, (cnt - first + kTileTokens - 1) / kTileTokens);
            int ctok[S::bt * 4] = {};
            const uint8_t* scale[S::bt * 2] = {};
            const uint8_t* a_src = nullptr;
            if constexpr (GATE) {
                // a padded row reads the block's first token: its outputs are never stored
#pragma unroll
                for (int i = 0; i < S::bt * 4; ++i) {
                    const int r = (lane >> 1) + 16 * i;
                    ctok[i] = a.ids[row0 + first + (first + r < cnt ? r : 0)];
                }
#pragma unroll
                for (int i = 0; i < S::bt * 2; ++i) {
                    const int r = lane + 32 * i;
                    const int tok = a.ids[row0 + first + (first + r < cnt ? r : 0)];
                    scale[i] = a.a4s + (size_t) tok * (size_t) (a.k / 16 * 2);
                }
            } else {
                a_src = a.a4 + (size_t) (a.tile_off[j] + S::bt * tp) * tile_stride;
            }
            for (int kt = 0; kt < steps; ++kt, ++step) {
                const int stage = step % kStages;
                mbar_wait(empty + stage, ((step / kStages) & 1) ^ 1);
                uint8_t* as = smem + stage * S::stage;
                if (lane == 0) {
                    if (kt % 2 == 0) {
                        uint8_t* ws = smem + (step / 2) % kStages * S::stage + S::kAStageBytes;
                        mbar_expect_tx(full + stage, S::b_bytes);
#pragma unroll
                        for (int b = 0; b < S::branches; ++b)
                            tma_load_2d(ws + b * S::features * S::sb, reinterpret_cast<const CUtensorMap*>(&maps.w[b]), kt / 2 * S::sb,
                                        j * a.erows[b] + rb * S::features, full + stage);
                    } else {
                        mbar_arrive(full + stage);   // no weights with this stage: the barrier's 33rd arrival
                    }
                }
                if constexpr (GATE) {
                    // a row's code bytes of the stage as four sectors: sector v holds 16-byte chunks 2 (v % 2) and 2 (v % 2) + 1 of term v / 2
#pragma unroll
                    for (int i = 0; i < S::bt * 4; ++i) {
                        const int r = (lane >> 1) + 16 * i;
                        if (r >= ntiles * kTileTokens) continue;
                        const int q = r % kTileTokens;
                        const uint8_t* src = a.a4 + (size_t) ctok[i] * (size_t) (a.k / 2 * 2) + (size_t) kt * (kStep / 2) + 16 * (lane & 1);
#pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            const int u = v >> 1, c = 2 * (v & 1) + (lane & 1);
                            uint8_t* dst = as + (u * S::bt + r / kTileTokens) * kAStage;
                            cp_async16(dst + q * 64 + ((c ^ ((q >> 1) & 3)) << 4), src + 32 * v);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < S::bt * 2; ++i) {
                        const int r = lane + 32 * i;
                        if (r < ntiles * kTileTokens) cp_async16(as + S::kAStageBytes + S::b_bytes + r * 16, scale[i] + (size_t) kt * 16);
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int ka = 2 * kt + u;
                        for (int c = lane; c < ntiles * (kAStage / 16); c += 32) {
                            const int tt = c / (kAStage / 16), off = c % (kAStage / 16);
                            cp_async16(as + (u * S::bt + tt) * kAStage + 16 * off,
                                       a_src + tt * tile_stride + (size_t) ka * kAStage + 16 * off);
                        }
                    }
                }
                cp_arrive(full + stage);
            }
        }
        return;
    }

    // consumers: warp cw's rows of every branch against all the block's tokens
    const int cw = warp - 1;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const int at = 16 * (tig >> 1) + 4 * (tig & 1);
    int step = 0;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        int j, tp, rb;
        job(task, j, tp, rb);
        const int row0 = a.bounds[j], cnt = a.bounds[j + 1] - row0, first = tp * S::kCols;
        const int columns = min(S::kCols, cnt - first);
        float acc[S::mt][S::branches][S::nt][4] = {};
        for (int kt = 0; kt < steps; ++kt, ++step) {
            const int stage = step % kStages;
            mbar_wait(full + stage, (step / kStages) & 1);
            const uint8_t* as0 = smem + stage * S::stage;
            const uint8_t* ts = as0 + S::kAStageBytes + S::b_bytes;                               // GATE: the stage's token scales
            const uint8_t* ws = smem + (step / 2) % kStages * S::stage + S::kAStageBytes;         // the super-blocks
            KqHead hd[S::branches][S::nt];
#pragma unroll
            for (int b = 0; b < S::branches; ++b)
#pragma unroll
                for (int n = 0; n < S::nt; ++n)
                    kq_head<WT>(hd[b][n], ws + (b * S::features + cw * S::warp_feat + n * 8 + group) * S::sb, kt & 1, at, ka.inv);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {   // 64 columns of the stage
                unsigned wr[S::branches][S::nt][6];
#pragma unroll
                for (int b = 0; b < S::branches; ++b)
#pragma unroll
                    for (int n = 0; n < S::nt; ++n)
                        kq_split<WT>(hd[b][n], ws + (b * S::features + cw * S::warp_feat + n * 8 + group) * S::sb + S::hdr + 32 * (2 * (kt & 1) + hh) + at,
                                     hh, tig, wr[b][n]);
                // two 16-token tiles at a time, so that no MMA waits for the one just issued on its accumulator
#pragma unroll
                for (int m0 = 0; m0 < S::mt; m0 += 2) {
                    if (m0 * 16 >= columns) break;
                    unsigned af[2][2][4], asc[2][2];
#pragma unroll
                    for (int t = 0; t < 2; ++t)
#pragma unroll
                        for (int g = 0; g < 2; ++g) {
                            const int base = (m0 + g) * 16;
                            if (base >= columns) continue;
                            const uint8_t* as = as0 + (t * S::bt + base / kTileTokens) * kAStage;
                            const int q0 = base % kTileTokens, row = q0 + a_row;
                            ldmatrix_x4(af[t][g][0], af[t][g][1], af[t][g][2], af[t][g][3], smem_addr(as + row * 64 + swz(row, hh * 32 + a_col)));
                            if constexpr (GATE) asc[t][g] = *(const uint32_t*) (ts + (base + sfa_row) * 16 + t * 8 + 4 * hh);
                            else asc[t][g] = *(const uint32_t*) (as + kACodeBytes + (q0 + sfa_row) * 8 + 4 * hh);
                        }
#pragma unroll
                    for (int x = 0; x < 4; ++x) {   // (weight term, activation term): (1, 1), (1, 2), (2, 1), and with four products (2, 2)
                        if ((x == 1 || x == 3) && ka.products <= x) break;
                        const int t = x & 1, w = 3 * (x >> 1);
#pragma unroll
                        for (int b = 0; b < S::branches; ++b)
#pragma unroll
                            for (int n = 0; n < S::nt; ++n)
#pragma unroll
                                for (int g = 0; g < 2; ++g)
                                    if ((m0 + g) * 16 < columns) mma_fp4(acc[m0 + g][b][n], af[t][g], wr[b][n][w], wr[b][n][w + 1], asc[t][g], wr[b][n][w + 2]);
                    }
                }
            }
            fence_reads();
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + stage);
        }
        if constexpr (GATE) {
            const float4 tail = make_float4(ka.unit, ka.unit, 1.0f, 0.0f);
#pragma unroll
            for (int m = 0; m < S::mt; ++m) {
                if (m * 16 >= columns) break;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int col = m * 16 + group + 8 * p;
                    if (col >= columns) continue;
                    const int64_t row = row0 + first + col;
                    const float g = a.gs[a.ids[row]];
                    uint16_t* out = a.h + row * a.ld + rb * S::features + cw * S::warp_feat + 2 * tig;
#pragma unroll
                    for (int n = 0; n < S::nt; ++n) {
                        const float v0 = swiglu_tail(__fmul_rn(acc[m][0][n][2 * p], g), __fmul_rn(acc[m][1][n][2 * p], g), tail);
                        const float v1 = swiglu_tail(__fmul_rn(acc[m][0][n][2 * p + 1], g), __fmul_rn(acc[m][1][n][2 * p + 1], g), tail);
                        const __nv_bfloat162 bf2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(out + 8 * n) = *reinterpret_cast<const uint32_t*>(&bf2);
                    }
                }
            }
        } else {
            // one warp stages 16 tokens at a time and stores whole 16-byte runs of each output row
            float* tile = reinterpret_cast<float*>(smem + kStages * S::stage) + cw * 16 * S::epi_stride;
            const int64_t tile0 = (int64_t) a.tile_off[j] + S::bt * tp;
#pragma unroll
            for (int m = 0; m < S::mt; ++m) {
                const int base = m * 16;
                if (base >= columns) break;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int fc = group + 8 * p, col = base + fc;
                    const float g = col < columns ? a.gs[(tile0 + col / kTileTokens) * kTileTokens + col % kTileTokens] * ka.unit : 0.0f;
#pragma unroll
                    for (int n = 0; n < S::nt; ++n)
                        *reinterpret_cast<float2*>(tile + fc * S::epi_stride + n * 8 + 2 * tig) =
                            make_float2(acc[m][0][n][2 * p] * g, acc[m][0][n][2 * p + 1] * g);
                }
                __syncwarp();
#pragma unroll
                for (int idx = lane; idx < 16 * (S::warp_feat / 4); idx += 32) {
                    const int lc = idx / (S::warp_feat / 4), r4 = (idx % (S::warp_feat / 4)) * 4;
                    const int col = base + lc;
                    if (col >= columns) continue;
                    const int64_t row = row0 + first + col;
                    const int f = rb * S::features + cw * S::warp_feat + r4;
                    const float4 v = *reinterpret_cast<const float4*>(tile + lc * S::epi_stride + r4);
                    if (a.dm16) {
                        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
                        *reinterpret_cast<uint2*>(a.dm16 + row * a.ld + f) =
                            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
                    } else {
                        *reinterpret_cast<float4*>(a.dm + row * a.ld + f) = v;
                    }
                }
                __syncwarp();
            }
        }
    }
}

// One product over the tensors w[0..branches), expert e's rows from row e * a.erows[b]
template <bool GATE, int WT> void launch_kq(const Args& a, const uint8_t* const (&w)[2], const KqArgs& ka, int64_t total_rows, cudaStream_t s) {
    using S = KqShape<GATE, WT>;
    static_assert(S::smem <= 99 * 1024, "a block's shared memory on compute capability 12.0");
    Maps maps{};
    // (cuTensorMapEncodeTiled: base 16-byte aligned, row stride a multiple of 16 below 2^40, box at most 256 a dimension and whole 16-byte runs without interleave:
    // https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html.  Rows of 1152, 1408, 288 or 352 bytes, boxes of 144 or 176)
    for (int b = 0; b < S::branches; ++b)
        encode_bytes(maps.w[b], w[b], (uint64_t) a.k / kStep * S::sb, (int64_t) a.erows[b] * a.n, S::sb, S::features, GATE);
    static std::atomic<int> sms[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (sms[dev].load(std::memory_order_acquire) == 0) {
        ck(cudaFuncSetAttribute(kernel_kq<GATE, WT>, cudaFuncAttributeMaxDynamicSharedMemorySize, S::smem), "smem");
        int c = 0;
        ck(cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev), "sm count");
        sms[dev].store(c, std::memory_order_release);
    }
    const int64_t tasks = max_blocks(total_rows, a.n) * (a.rows / S::features);
    const unsigned grid = (unsigned) std::min<int64_t>(tasks, sms[dev].load(std::memory_order_acquire));
    kernel_kq<GATE, WT><<<grid, S::threads, S::smem, s>>>(maps, a, ka);
    ck(cudaGetLastError(), "tma expert gemm, K-quant rows");
}

}  // namespace tma
}  // namespace

bool kq_fits(const StackedKq& b, const char** why) {
    const char* w = nullptr;
    const auto known = [](int t) { return t == kKqQ4 || t == kKqQ5; };
    if (b.n <= 0 || b.n > 1024 || !tma::fits(b.n_embd, b.ff) || b.ff != 512 || b.n_embd != 2048) w = "expert shape";
    else if (!known(b.gu_type) || !known(b.d_type)) w = "expert types other than Q4_K and Q5_K";
    else if (b.gate == nullptr || b.up == nullptr || b.down == nullptr) w = "expert tensors missing";
    else if (((uintptr_t) b.gate | (uintptr_t) b.up | (uintptr_t) b.down) & 15u) w = "expert tensors not 16-byte aligned";
    else {
        const size_t gr = kq_row_bytes(b.gu_type, b.n_embd), dr = kq_row_bytes(b.d_type, b.ff);
        if (b.g_stride < gr * (size_t) b.ff || b.u_stride < gr * (size_t) b.ff || b.d_stride < dr * (size_t) b.n_embd || b.g_stride % gr != 0 ||
            b.u_stride % gr != 0 || b.d_stride % dr != 0) w = "expert strides are not whole rows";
    }
    if (why != nullptr) *why = w;
    return w == nullptr;
}

// run_stacked's three steps (gate/up with the SwiGLU into BF16 H, H to two FP4 terms, down)
void run_kq(const StackedKq& b, void* stream) {
    if (b.total_rows <= 0) return;
    const char* why = nullptr;
    if (!kq_fits(b, &why)) throw std::runtime_error(std::string("prefill fp4: ") + why);
    if (!b.two_x || !b.two_h) throw std::runtime_error("prefill fp4: K-quant experts take activations of two terms");
    const cudaStream_t s = (cudaStream_t) stream;
    const int kN = b.n_embd, kFF = b.ff;
    const size_t gr = kq_row_bytes(b.gu_type, kN), dr = kq_row_bytes(b.d_type, kFF);
    const tma::KqArgs ka{kKqUnit, 1.0f / kKqUnit, b.products};
    tma::Args a{};
    a.n = b.n; a.bounds = b.bounds; a.tile_off = b.tile_off; a.blk_off = b.blk_off; a.blk_gate = b.blk_gate; a.ids = b.ids;
    a.rows = kFF; a.k = kN;
    a.erows[0] = (int) (b.g_stride / gr); a.erows[1] = (int) (b.u_stride / gr);
    a.a4 = (const uint8_t*) b.a4x;
    a.a4s = (const uint8_t*) b.a4x + (size_t) b.tokens * (size_t) kN;
    a.gs = b.gsx; a.h = b.h_bf16; a.ld = kFF;
    const uint8_t* const gu[2] = {b.gate, b.up};
    if (b.gu_type == kKqQ4) tma::launch_kq<true, kKqQ4>(a, gu, ka, b.total_rows, s);
    else tma::launch_kq<true, kKqQ5>(a, gu, ka, b.total_rows, s);

    const unsigned qblocks = (unsigned) std::min<int64_t>(1024, (b.total_rows + 7) / 8);
    quantize_bf16_kernel<512, true><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
    ck(cudaGetLastError(), "quantize_bf16");

    a.rows = kN; a.k = kFF;
    a.erows[0] = (int) (b.d_stride / dr); a.erows[1] = 0;
    a.a4 = (const uint8_t*) b.a4h; a.a4s = nullptr; a.gs = b.gsh; a.h = nullptr; a.dm = b.dm; a.dm16 = b.dm16; a.ld = kN;
    const uint8_t* const dn[2] = {b.down, nullptr};
    if (b.d_type == kKqQ4) tma::launch_kq<false, kKqQ4>(a, dn, ka, b.total_rows, s);
    else tma::launch_kq<false, kKqQ5>(a, dn, ka, b.total_rows, s);
}
}  // namespace basalt::prefill::fp4
// ===== END Apache-2.0 section =====
