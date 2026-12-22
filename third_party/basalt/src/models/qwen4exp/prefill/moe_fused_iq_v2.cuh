// Adapted from Basalt src/models/qwen4exp/prefill/moe_fused_iq_v2.cuh @ cad2bacd (v0.10.0) (MIT, Copyright (c) 2026 Jesús Gulfo; FLE: Q5_K (split super-block with qh, aligned buffers), Batch::dblob)
// src/models/qwen4exp/prefill/moe_fused_iq_v2.cuh - the v2 kernel of moe_fused_iq.cu:
// raw weight bytes by cp.async, decoded straight into the MMA fragments, items from an atomic counter.
#pragma once

#include <cuda_bf16.h>
#include "moe_fused_iq_dev.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>

namespace basalt::prefill::fused {
namespace {
// ---- v2 (see the top of moe_fused_iq.cu).  A work item: 256 weight rows (gate/up: 128 features, the gate and up rows
// of 8 features per m16 tile as above; down: 256 outputs) x up to 128 routed rows of one expert (group()'s 64-row tiles
// in pairs).  8 warps, warp w: weight rows 32 w.. (two m16 tiles) x all the item's routed rows (16 n8 tiles).  Along
// K: chunks of 128 values (the activations: codes, d_x and for Q4_K s_x per 32, two stages) and units of raw weight
// bytes (a 256-value super-block = two chunks; split half-super-blocks for IQ4_XS/Q4_K = one chunk; two 34-byte Q8_0
// blocks = half a chunk; or 18-byte Q2_0/IQ4_NL blocks = one chunk, two buffers).
constexpr int V2_THREADS = 256;
constexpr int V2_WR = 256;                                  // weight rows per item
constexpr int V2_NR = 128;                                  // routed rows per item
constexpr int V2_CSTR = 144;                                // bytes per routed row of a chunk: 128 codes + 16
constexpr int V2_PF = 2;                                    // raw units into L2 ahead
static_assert(V2_THREADS == V2_WR, "a thread per weight row for the L2 prefetches");
constexpr int V2_SMEM_MAX = 99 * 1024;                      // dynamic shared memory a block may opt into
// gate/up: d_w's factor on the super-block's d
__host__ __device__ constexpr float v2_dsf(int t) {
    return t == T_IQ3_XXS ? 0.25f : (t == T_IQ3_S || t == T_IQ4_XS || t == T_Q4_K || t == T_Q8_0) ? 1.0f : 0.125f;
}
template <int WT, bool GU> struct V2 {
    // FLE (prefill in FLE, 21.12.2026): Q5_K as a split super-block with a minimum like Q4_K: the even unit is the raw
    // header (d, dmin, scales, qh: 48 bytes) and qs 0..63, the odd unit qs 64..127.  Its rows must be 16-byte aligned
    // (FLE's expert tensors are: rows of 1408 / 352 bytes), so its buffers carry no slack: an even and an odd buffer of
    // their own sizes (112 and 64 bytes a row), and the saved header holds the high bits of sub-blocks 4-7 as four
    // 32-bit masks (16 + 16 bytes) - 98,832 bytes of shared memory.
    static constexpr bool SPLIT_SB = (WT == T_IQ4_XS || WT == T_Q4_K || WT == T_Q5_K);
    static constexpr bool HALF_CHUNK = (WT == T_Q8_0);
    static constexpr bool HAS_MIN = (WT == T_Q4_K || WT == T_Q5_K);
    static constexpr bool ALIGNED16 = (WT == T_Q5_K);       // rows 16-byte aligned (checked on the host)
    static constexpr int HDR_RAW = WT == T_Q5_K ? 48 : WT == T_Q4_K ? 16 : WT == T_IQ4_XS ? 8 : 0;   // header in the block
    static constexpr int HDR_BYTES = WT == T_Q5_K ? 32 : HDR_RAW;                                    // header saved per row
    // max raw bytes per row transferred in one unit
    static constexpr int RB = SPLIT_SB ? (HDR_RAW + 64)
                            : HALF_CHUNK ? 68
                            : (GU ? block_bytes(WT) : (WT == T_Q2_0 ? 2 : 4) * 18);
    static constexpr int CPR = (SPLIT_SB || HALF_CHUNK) ? 1 : (GU ? 2 : 1);   // chunks per unit (HALF_CHUNK uses 2 units/chunk)
    // the raw copies' granularity: 16 bytes, or 4 where a unit and its offset within 16 would not fit a slot
    static constexpr int CG = ALIGNED16 ? 16 : (RB + 14 <= 112 ? 16 : 4);
    // bytes per row of a raw buffer: >= RB + CG - 2 (the blobs are 2-byte aligned), a multiple of 16; SLOT0 the even
    // units' buffer, SLOT1 the odd units'
    static constexpr int SLOT = ALIGNED16 ? RB : WT == T_Q4_K ? 96 : (RB + CG - 2 <= 80 ? 80 : 112);
    static constexpr int SLOT0 = SLOT;
    static constexpr int SLOT1 = ALIGNED16 ? 64 : SLOT;
    static constexpr int NP = SLOT / CG;
    static constexpr int NP1 = SLOT1 / CG;
    static constexpr bool P16 = GU && per16(WT);            // a scale per 16 values: two m16n8k16 per sub-block
    static constexpr int ACT_BYTES = V2_NR * V2_CSTR + (HAS_MIN ? 8 : 4) * V2_NR * 4;
    static constexpr int ACT_CP = HAS_MIN ? 16 : 12;        // 8x cp16 codes + 4x cp4 d_x (+ 4x cp4 s_x for Q4_K)
    static constexpr int OFF_RAW = 2 * ACT_BYTES;
    static constexpr int RAWBUF = V2_WR * SLOT;
    static constexpr int RAWBUF1 = V2_WR * SLOT1;
    static constexpr int OFF_SROW = OFF_RAW + RAWBUF + RAWBUF1;
    static constexpr int OFF_HDR = OFF_SROW + V2_NR * 4;
    static constexpr int HDR_SMEM = V2_WR * HDR_BYTES;
    static constexpr int OFF_GRID = OFF_HDR + HDR_SMEM;
    // the codebook in shared memory when it fits, else read from global memory
    static constexpr int GSM = GU && grid_bytes(WT) > 0 && OFF_GRID + grid_bytes(WT) + 16 <= V2_SMEM_MAX ? grid_bytes(WT) : 0;
    static constexpr int OFF_MISC = OFF_GRID + GSM;
    static constexpr int SMEM = OFF_MISC + 16;
    static_assert((ALIGNED16 ? SLOT >= RB && SLOT1 >= 64 : SLOT >= RB + CG - 2) && SLOT % 16 == 0 && SLOT1 % 16 == 0 &&
                  SMEM <= V2_SMEM_MAX, "v2 layout");
    static_assert(V2_WR * NP % V2_THREADS == 0 && V2_WR * NP1 % V2_THREADS == 0 && V2_NR * ACT_CP % V2_THREADS == 0,
                  "v2 copy loops");
    static_assert(16 * V2_NR * 4 <= ACT_BYTES, "the H scale and sum exchange fits in a chunk stage");
};

// FLE: expert e's blob (gate rows; down rows when `down` and the batch carries them on their own)
__device__ __forceinline__ const uint8_t* v2_blob(const Batch& b, int e, bool down) {
    if (b.gbase != nullptr) return down ? b.dbase + (size_t) e * b.dstride : b.gbase + (size_t) e * b.gstride;
    if (down && b.dblob[e - b.e0] != nullptr) return b.dblob[e - b.e0];
    return b.blob[e - b.e0];
}

// GU: gate/up rows of format WT against the tokens' activations, SwiGLU, H to int8 per 32 features into `out`.  !GU:
// down rows of format WT against H, FP32 into `dm`.  `ctr`: the launch's item counter, zero at the start.
template <int WT, bool GU>
__global__ void __launch_bounds__(V2_THREADS, 1)
v2_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
          const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm, int* __restrict__ ctr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = V2<WT, GU>;
    extern __shared__ __align__(16) uint8_t smem[];
    int* srow = (int*) (smem + C::OFF_SROW);                   // the activation row of each routed row
    int* misc = (int*) (smem + C::OFF_MISC);                   // [0] an item, [1] the next item
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2;
    const uint32_t t = lane & 3;
    [[maybe_unused]] const uint32_t* sgrid = nullptr;
    if constexpr (GU && grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        if constexpr (C::GSM > 0) {
            for (int i = tid; i < C::GSM / 4; i += V2_THREADS) ((uint32_t*) (smem + C::OFF_GRID))[i] = gs[i];
            sgrid = (const uint32_t*) (smem + C::OFF_GRID);
        } else {
            sgrid = gs;
        }
    }
    [[maybe_unused]] uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_NL || WT == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int k_dim = GU ? geo.n_embd : geo.n_ff;
    const int nc = k_dim / 128;
    const int nu = C::HALF_CHUNK ? 2 * nc : nc / C::CPR;
    const int nfb = (GU ? 2 * geo.n_ff : geo.n_embd) / V2_WR;
    const int act_ld = (k_dim / 64) * AB;
    const int n_h_blk = geo.n_ff / 64;
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * nfb;
    // ldsm4 of a pair of n8 tiles: lanes 0-7 tile 2p bytes 0-15, 8-15 tile 2p bytes 16-31, 16-31 the same of 2p + 1
    const int b_lane = ((lane & 7) + 8 * (lane >> 4)) * V2_CSTR + 16 * ((lane >> 3) & 1);
    // local weight row r of item block f: gate/up - feature 128 f + 8 (r >> 4) + (r & 7), its up row when bit 3 is set
    auto row_ptr = [&](const uint8_t* bl, int f, int r) -> const uint8_t* {
        if constexpr (GU)
            return bl + ((r & 8) ? geo.up_off : 0) + (size_t) (128 * f + 8 * (r >> 4) + (r & 7)) * geo.gu_row;
        else
            return bl + ((b.gbase != nullptr || b.dblob[0] != nullptr) ? 0 : geo.down_off) + (size_t) (V2_WR * f + r) * geo.d_row;   // FLE: own down rows
    };
    auto unit_off = [](int u) -> int {
        if constexpr (C::SPLIT_SB) return (u >> 1) * block_bytes(WT) + ((u & 1) ? (C::HDR_RAW + 64) : 0);
        else return u * C::RB;
    };
    auto unit_len = [](int u) -> int {
        if constexpr (C::SPLIT_SB) return (u & 1) ? 64 : (C::HDR_RAW + 64);
        else return C::RB;
    };
    auto prefetch_unit = [&](const uint8_t* p, int u) {   // a unit spans at most two lines
        const int off = unit_off(u), len = unit_len(u);
        pf_l2(p + off);
        pf_l2(p + off + len - 1);
    };

    if (tid == 0) misc[0] = atomicAdd(ctr, 1);
    __syncthreads();                                            // misc[0], the codebook
    int w = misc[0];
    while (w < nwork) {
        const int2 tl = tb.tiles[t0 + w / nfb];
        const int fb = w % nfb, e = tl.x, row0 = tl.y;
        if (((row0 - tb.off[e]) & (V2_NR - 1)) != 0) {          // the second tile of an item: the next one
            __syncthreads();                                    // every thread has read misc[0]
            if (tid == 0) misc[0] = atomicAdd(ctr, 1);
            __syncthreads();
            w = misc[0];
            continue;
        }
        const int nrows = min(V2_NR, tb.off[e + 1] - row0), npairs = (nrows + 15) >> 4;
        const uint8_t* blob = v2_blob(b, e, !GU);                // FLE: gbase / dblob
        int nxt = 0;
        if (tid == 0) nxt = atomicAdd(ctr, 1);                  // the next item, read after the first chunk
        if (tid < V2_NR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : 0;
        // this lane's weight rows (m tile i, half hh: local row 32 warp + 16 i + 8 hh + g): their offset within CG
        uint32_t lo4[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
                lo4[i][hh] = (uint32_t) (uintptr_t) row_ptr(blob, fb, 32 * warp + 16 * i + 8 * hh + g) & (C::CG - 1u);
        const uint8_t* myrow = row_ptr(blob, fb, tid);
        [[maybe_unused]] const uint32_t lo_tid = (uint32_t) (uintptr_t) myrow & (C::CG - 1u);
        __syncthreads();                                        // srow

        auto load_raw = [&](int u) {                            // unit u of every row into buffer u & 1
            const int off = unit_off(u), len = unit_len(u);
            if constexpr (C::ALIGNED16) {                       // Q5_K: aligned rows, the odd buffer has its own size
                const int dst = C::OFF_RAW + ((u & 1) ? C::RAWBUF : 0);
                const int slot = (u & 1) ? C::SLOT1 : C::SLOT0, np = len / 16;
                for (int idx = tid; idx < V2_WR * np; idx += V2_THREADS) {
                    const int r = idx / np, p = idx - r * np;
                    cp16(smem + dst + r * slot + 16 * p, row_ptr(blob, fb, r) + off + 16 * p);
                }
                return;
            }
            const int dst = C::OFF_RAW + (u & 1) * C::RAWBUF;
#pragma unroll
            for (int k = 0; k < V2_WR * C::NP / V2_THREADS; ++k) {
                const int idx = tid + k * V2_THREADS, r = idx / C::NP, p = idx - r * C::NP;
                const uint8_t* a = row_ptr(blob, fb, r) + off;
                const uint32_t mis = (uint32_t) (uintptr_t) a & (C::CG - 1u);
                if (p < (int) ((mis + len + C::CG - 1) / C::CG)) {
                    if constexpr (C::CG == 16) cp16(smem + dst + r * C::SLOT + 16 * p, a - mis + 16 * p);
                    else cp4(smem + dst + r * C::SLOT + C::CG * p, a - mis + C::CG * p);
                }
            }
        };
        auto load_act = [&](int c) {                            // chunk c of every routed row into stage c & 1
            const int so = (c & 1) * C::ACT_BYTES;
#pragma unroll
            for (int k = 0; k < V2_NR * C::ACT_CP / V2_THREADS; ++k) {
                const int idx = tid + k * V2_THREADS, r = idx / C::ACT_CP, p = idx - r * C::ACT_CP;
                if (r >= nrows) break;
                const uint8_t* s = act + (size_t) srow[r] * act_ld + (size_t) (2 * c) * AB;
                if (p < 8) cp16(smem + so + r * V2_CSTR + 16 * p, s + (p >> 2) * AB + 16 * (p & 3));
                else if (p < 12) cp4(smem + so + V2_NR * V2_CSTR + 4 * ((p - 8) * V2_NR + r),
                                     s + ((p - 8) >> 1) * AB + 64 + 4 * (p & 1));
                else if constexpr (C::HAS_MIN)
                    cp4(smem + so + V2_NR * V2_CSTR + 4 * ((4 + (p - 12)) * V2_NR + r),
                        s + ((p - 12) >> 1) * AB + 72 + 4 * (p & 1));
            }
        };
        auto prefetch_next_item = [&]() {
            const int wn = misc[1];
            if (wn < nwork) {
                const int2 tn = tb.tiles[t0 + wn / nfb];
                if (((tn.y - tb.off[tn.x]) & (V2_NR - 1)) == 0) {
                    const uint8_t* nrow = row_ptr(v2_blob(b, tn.x, !GU), wn % nfb, tid);
#pragma unroll
                    for (int u = 0; u < V2_PF; ++u)
                        if (u < nu) prefetch_unit(nrow, u);
                }
            }
        };
        load_raw(0);
        load_act(0);
        cp_commit();
#pragma unroll
        for (int u = 1; u <= V2_PF; ++u)
            if (u < nu) prefetch_unit(myrow, u);

        float acc[2][16][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
        uint32_t pr[2][2];                                      // the unit's rows in shared memory
        [[maybe_unused]] uint32_t qhc[2][2][2] = {};            // FLE Q5_K: the lane's qh words of the chunk's rows
        [[maybe_unused]] uint32_t hro[2][2];                    // SPLIT_SB: the super-block header offset
        [[maybe_unused]] float dd[2][2];                        // gate/up: the super-block's d times v2_dsf
        auto run_subblock = [&](int so, int c, int j) {
            // A fragments: {row g lo, row g + 8 lo, row g hi, row g + 8 hi}; per row d_w and -1.5 * 2^23 * d_w
            // (P16: dw / nm values 0-15, dw2 / nm2 values 16-31; HAS_MIN: dw2 is -dmin * m)
            uint32_t a[2][4];
            float dw[2][2], nm[2][2];
            [[maybe_unused]] float dw2[2][2], nm2[2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    uint32_t lo, hi;
                    float d0, d1;
                    const int ib = (GU || C::SPLIT_SB) ? 4 * (c & 1) + j : j;
                    const uint32_t qro = C::SPLIT_SB && ((c & 1) == 0) ? pr[i][hh] + C::HDR_RAW : pr[i][hh];
                    v2_dec<WT>(smem, qro, C::SPLIT_SB ? hro[i][hh] : pr[i][hh], ib, t, sgrid, kv,
                               (GU && !C::HAS_MIN && !C::HALF_CHUNK) ? dd[i][hh] : 0.0f, lo, hi, d0, d1, qhc[i][hh][0], qhc[i][hh][1]);
                    a[i][hh] = lo;
                    a[i][2 + hh] = hi;
                    dw[i][hh] = d0;
                    nm[i][hh] = -MAGICF * d0;
                    if constexpr (C::P16) {
                        dw2[i][hh] = d1;
                        nm2[i][hh] = -MAGICF * d1;
                    } else if constexpr (C::HAS_MIN) {
                        dw2[i][hh] = d1;
                    }
                }
            const float* sdx = (const float*) (smem + so + V2_NR * V2_CSTR) + j * V2_NR;
            [[maybe_unused]] const float* ssx = (const float*) (smem + so + V2_NR * V2_CSTR) + (4 + j) * V2_NR;
#pragma unroll
            for (int np = 0; np < 8; ++np) {
                if (np >= npairs) break;
                uint32_t bq[4];                                 // {tile 2np b0, b1, tile 2np + 1 b0, b1}
                ldsm4(bq, smem + so + b_lane + np * 16 * V2_CSTR + 32 * j);
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    const float2 dx = *(const float2*) (sdx + 16 * np + 8 * nn + 2 * t);
                    [[maybe_unused]] float2 sx{};
                    if constexpr (C::HAS_MIN) sx = *(const float2*) (ssx + 16 * np + 8 * nn + 2 * t);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        float* ac = acc[i][2 * np + nn];
                        if constexpr (C::P16) {
                            // the halves' dots each times their d_w, their sum times d_x
                            int d[4], e[4];
                            mma16(d, a[i][0], a[i][1], bq[2 * nn]);
                            mma16(e, a[i][2], a[i][3], bq[2 * nn + 1]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const int h = q >> 1;
                                const float v = __fmaf_rn(__int_as_float(d[q]), dw[i][h], nm[i][h]) +
                                                __fmaf_rn(__int_as_float(e[q]), dw2[i][h], nm2[i][h]);
                                ac[q] = __fmaf_rn(v, (q & 1) ? dx.y : dx.x, ac[q]);
                            }
                            continue;
                        }
                        int d[4];
                        mma32(d, a[i], bq[2 * nn], bq[2 * nn + 1]);
                        // D = 1.5 * 2^23 + dot (rows g, g + 8 x columns 2t, 2t + 1)
                        if constexpr (C::HAS_MIN) {
                            ac[0] = __fmaf_rn(dw2[i][0], sx.x, __fmaf_rn(__fmaf_rn(__int_as_float(d[0]), dw[i][0], nm[i][0]), dx.x, ac[0]));
                            ac[1] = __fmaf_rn(dw2[i][0], sx.y, __fmaf_rn(__fmaf_rn(__int_as_float(d[1]), dw[i][0], nm[i][0]), dx.y, ac[1]));
                            ac[2] = __fmaf_rn(dw2[i][1], sx.x, __fmaf_rn(__fmaf_rn(__int_as_float(d[2]), dw[i][1], nm[i][1]), dx.x, ac[2]));
                            ac[3] = __fmaf_rn(dw2[i][1], sx.y, __fmaf_rn(__fmaf_rn(__int_as_float(d[3]), dw[i][1], nm[i][1]), dx.y, ac[3]));
                        } else {
                            ac[0] = __fmaf_rn(__fmaf_rn(__int_as_float(d[0]), dw[i][0], nm[i][0]), dx.x, ac[0]);
                            ac[1] = __fmaf_rn(__fmaf_rn(__int_as_float(d[1]), dw[i][0], nm[i][0]), dx.y, ac[1]);
                            ac[2] = __fmaf_rn(__fmaf_rn(__int_as_float(d[2]), dw[i][1], nm[i][1]), dx.x, ac[2]);
                            ac[3] = __fmaf_rn(__fmaf_rn(__int_as_float(d[3]), dw[i][1], nm[i][1]), dx.y, ac[3]);
                        }
                    }
                }
            }
        };

#pragma unroll 1
        for (int c = 0; c < nc; ++c) {
            const int so = (c & 1) * C::ACT_BYTES;
            if constexpr (C::HALF_CHUNK) {
                // Q8_0: two 68-byte raw units (64 values each) per 128-value activation chunk
                cp_wait<0>();
                __syncthreads();
                load_raw(2 * c + 1);
                if (2 * c + 1 + V2_PF < nu) prefetch_unit(myrow, 2 * c + 1 + V2_PF);
                cp_commit();
                if (c == 1) prefetch_next_item();
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh)
                        pr[i][hh] = C::OFF_RAW + (32 * warp + 16 * i + 8 * hh + g) * C::SLOT +
                                    ((lo4[i][hh] + (2 * c) * C::RB) & (C::CG - 1u));
                run_subblock(so, c, 0);
                run_subblock(so, c, 1);
                if (c == 0 && tid == 0) misc[1] = nxt;
                cp_wait<0>();
                __syncthreads();
                if (c + 1 < nc) {
                    load_act(c + 1);
                    load_raw(2 * (c + 1));
                    if (2 * (c + 1) + V2_PF < nu) prefetch_unit(myrow, 2 * (c + 1) + V2_PF);
                }
                cp_commit();
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh)
                        pr[i][hh] = C::OFF_RAW + C::RAWBUF + (32 * warp + 16 * i + 8 * hh + g) * C::SLOT +
                                    ((lo4[i][hh] + (2 * c + 1) * C::RB) & (C::CG - 1u));
                run_subblock(so, c, 2);
                run_subblock(so, c, 3);
            } else {
                cp_wait<0>();
                __syncthreads();                                // chunk c landed; chunk c - 1 is done everywhere
                if constexpr (C::SPLIT_SB) {
                    // Save the super-block header into OFF_HDR during the even chunk (read on the odd chunk after its
                    // barrier, after buffer 0 is reused by chunk c + 2).
                    if ((c & 1) == 0) {
                        const uint32_t src_off = C::OFF_RAW + tid * C::SLOT + ((lo_tid + unit_off(c)) & (C::CG - 1u));
                        uint32_t* hdst = (uint32_t*) (smem + C::OFF_HDR + tid * C::HDR_BYTES);
                        if constexpr (WT == T_Q5_K) {
                            // d, dmin, scales; then per lane t (values 4t.. and 16 + 4t..) one word of the high nibbles of qh:
                            // byte k = qh[4t + k] >> 4 | (qh[16 + 4t + k] >> 4) << 4 (the bits of sub-blocks 4-7)
#pragma unroll
                            for (int k = 0; k < 4; ++k) hdst[k] = lds32_2a(smem, src_off + 4 * k);
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                const uint32_t wa = lds32_2a(smem, src_off + 16 + 4 * k), wb = lds32_2a(smem, src_off + 32 + 4 * k);
                                hdst[4 + k] = ((wa >> 4) & 0x0F0F0F0Fu) | (wb & 0xF0F0F0F0u);
                            }
                        } else {
#pragma unroll
                            for (int k = 0; k < C::HDR_BYTES / 4; ++k) hdst[k] = lds32_2a(smem, src_off + 4 * k);
                        }
                    }
                }
                if (c + 1 < nc) {
                    load_act(c + 1);
                    if ((c + 1) % C::CPR == 0) {
                        const int u = (c + 1) / C::CPR;
                        load_raw(u);
                        if (u + V2_PF < nu) prefetch_unit(myrow, u + V2_PF);
                    }
                }
                cp_commit();
                if (c == 1) prefetch_next_item();
                if (c % C::CPR == 0) {
                    const int u = c / C::CPR;
                    const int uoff = unit_off(u);
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int hh = 0; hh < 2; ++hh) {
                            const int ridx = 32 * warp + 16 * i + 8 * hh + g;
                            pr[i][hh] = C::OFF_RAW + (u & 1) * C::RAWBUF + ridx * ((u & 1) ? C::SLOT1 : C::SLOT0) +
                                        ((lo4[i][hh] + uoff) & (C::CG - 1u));
                            if constexpr (C::SPLIT_SB) {
                                hro[i][hh] = (c & 1) ? (C::OFF_HDR + ridx * C::HDR_BYTES) : pr[i][hh];
                                if constexpr (GU && !C::HAS_MIN) {
                                    if ((c & 1) == 0) dd[i][hh] = half_at(lds16(smem, pr[i][hh])) * v2_dsf(WT);
                                }
                            } else if constexpr (GU) {
                                dd[i][hh] = half_at(lds16(smem, pr[i][hh])) * v2_dsf(WT);
                            }
                        }
                }
                if constexpr (WT == T_Q5_K) {   // the lane's qh words: raw in the even chunk, the saved word in the odd one
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int hh = 0; hh < 2; ++hh) {
                            qhc[i][hh][0] = lds32_2a(smem, hro[i][hh] + 16 + 4 * t);
                            if ((c & 1) == 0) qhc[i][hh][1] = lds32_2a(smem, hro[i][hh] + 32 + 4 * t);
                        }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) run_subblock(so, c, j);
                if (c == 0 && tid == 0) misc[1] = nxt;
            }
        }

        // columns past nrows hold garbage: they are never written, and no reduction below mixes columns
        if constexpr (GU) {
            // SwiGLU of feature 128 fb + 16 warp + 8 i + g; H per routed row and 32 features (warps 2k and 2k + 1):
            // each warp's max and quantized sum over its 16, exchanged through the chunk stage the last chunk did not use
            float* sam = (float*) (smem + (nc & 1) * C::ACT_BYTES);   // [warp][routed row]
            int* ssum = (int*) (sam + 8 * V2_NR);                     // [warp][routed row]
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    float am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float gt = acc[i][n][cc], up = acc[i][n][2 + cc];
                        const float h = gt / (1.0f + __expf(-gt)) * up;
                        acc[i][n][cc] = h;
                        am = fmaxf(am, fabsf(h));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    acc[0][n][2 + cc] = am;
                    if (g == 0) sam[warp * V2_NR + 8 * n + 2 * t + cc] = am;
                }
            __syncthreads();
            const int blk = 4 * fb + (warp >> 1), hh = blk & 1;
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int r = 8 * n + 2 * (int) t + cc;
                    const float am = fmaxf(acc[0][n][2 + cc], sam[(warp ^ 1) * V2_NR + r]);
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    int sq = 0;
                    uint8_t* o = out + (size_t) (row0 + r) * ((size_t) n_h_blk * AB) + (blk >> 1) * AB;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int qv = __float2int_rn(acc[i][n][cc] * inv);
                        sq += qv;
                        if (r < nrows) o[32 * hh + 16 * (warp & 1) + 8 * i + g] = (uint8_t) (int8_t) qv;
                    }
#pragma unroll
                    for (int o_sh = 4; o_sh < 32; o_sh <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o_sh);
                    if (g == 0) ssum[warp * V2_NR + r] = sq;
                    if (r < nrows && (warp & 1) == 0 && g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                }
            __syncthreads();
            if ((warp & 1) == 0 && g == 0) {
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc) {
                        const int r = 8 * n + 2 * (int) t + cc;
                        if (r < nrows) {
                            const float am = fmaxf(acc[0][n][2 + cc], sam[(warp ^ 1) * V2_NR + r]);
                            uint8_t* o = out + (size_t) (row0 + r) * ((size_t) n_h_blk * AB) + (blk >> 1) * AB;
                            const int stot = ssum[warp * V2_NR + r] + ssum[(warp ^ 1) * V2_NR + r];
                            *(float*) (o + 72 + 4 * hh) = (am / 127.0f) * (float) stot;
                        }
                    }
            }
        } else if (geo.acc != nullptr && geo.vec != 1) {
            // FLE: the same with float2 / float4 adds. A lane holds column g of rows r0 and r0+1; lanes g and g^1 (lane^4) swap one
            // value so each holds two neighbouring columns of one row (even g row r0, odd g row r0+1), and for float4 lanes g and g^2
            // (lane^8) swap those pairs, lanes with g&2 == 0 then hold four columns. Every lane takes part in the shuffles.
            const int vec = geo.vec;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const int r0 = 8 * n + 2 * (int) t;
                const bool ok0 = r0 < nrows, ok1 = r0 + 1 < nrows;
                const float w0 = ok0 ? geo.wrow[row0 + r0] : 0.0f;
                const float w1 = ok1 ? geo.wrow[row0 + r0 + 1] : 0.0f;
                const size_t cbase = (size_t) (V2_WR * fb + 32 * warp);
                float* o0 = ok0 ? geo.acc + (size_t) src[row0 + r0] * geo.n_embd + cbase : nullptr;
                float* o1 = ok1 ? geo.acc + (size_t) src[row0 + r0 + 1] * geo.n_embd + cbase : nullptr;
                const bool odd = (g & 1) != 0;
                const bool mine = odd ? ok1 : ok0;
                float* om = odd ? o1 : o0;
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int hq = 0; hq < 2; ++hq) {
                        const int cb = 16 * i + 8 * hq;
                        const float v0 = acc[i][n][2 * hq] * w0, v1 = acc[i][n][2 * hq + 1] * w1;
                        const float x = __shfl_xor_sync(0xffffffffu, odd ? v0 : v1, 4);
                        const float2 p = odd ? make_float2(x, v1) : make_float2(v0, x);
                        if (vec == 2) {
                            if (mine) atomicAdd((float2*) (om + cb + (g & ~1)), p);
                        } else {
                            const float y0 = __shfl_xor_sync(0xffffffffu, p.x, 8);
                            const float y1 = __shfl_xor_sync(0xffffffffu, p.y, 8);
                            if ((g & 2) == 0 && mine) atomicAdd((float4*) (om + cb + (g & ~3)), make_float4(p.x, p.y, y0, y1));
                        }
                    }
            }
        } else if (geo.acc != nullptr) {   // FLE: the combine here - weighted atomic adds into the token's FP32 row
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int r = 8 * n + 2 * (int) t + cc;
                    if (r < nrows) {
                        const float wr = geo.wrow[row0 + r];
                        float* o = geo.acc + (size_t) src[row0 + r] * geo.n_embd + V2_WR * fb + 32 * warp + g;
#pragma unroll
                        for (int i = 0; i < 2; ++i)
#pragma unroll
                            for (int hq = 0; hq < 2; ++hq) atomicAdd(o + 16 * i + 8 * hq, acc[i][n][2 * hq + cc] * wr);
                    }
                }
        } else if (geo.d16) {   // FLE: BF16 down rows (the combine reads them in the next hc read)
            uint16_t* d16 = reinterpret_cast<uint16_t*>(dm);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = 8 * n + 2 * (int) t + (q & 1);
                        if (r < nrows)
                            d16[(size_t) (row0 + r) * geo.n_embd + V2_WR * fb + 32 * warp + 16 * i + 8 * (q >> 1) + g] =
                                __bfloat16_as_ushort(__float2bfloat16_rn(acc[i][n][q]));
                    }
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = 8 * n + 2 * (int) t + (q & 1);
                        if (r < nrows)
                            dm[(size_t) (row0 + r) * geo.n_embd + V2_WR * fb + 32 * warp + 16 * i + 8 * (q >> 1) + g] =
                                acc[i][n][q];
                    }
        }
        __syncthreads();                                        // the item is done with every buffer; misc[1]
        w = misc[1];
    }
#endif
}
}  // namespace
}  // namespace basalt::prefill::fused
