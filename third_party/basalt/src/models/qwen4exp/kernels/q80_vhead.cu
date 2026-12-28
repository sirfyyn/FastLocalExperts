// Adapted from Basalt src/models/qwen4exp/kernels/q80_vhead.cu @ 3f19e3dc (main, v0.11.0 plus #4119's counters) (MIT, Copyright (c) 2026 Jesús Gulfo; originated in Strata, MIT)
// src/models/qwen4exp/kernels/q80_vhead.cu - see include/basalt/models/qwen4exp/kernels/q80_vhead.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose Q8_0 x q8_1 dot the exact rows repeat.
//
// FLE: n_in 2048 only; the share of the head on another card (link, post / fetch / list / merge) and the wide exact pass (q80p_mmvq from 6 columns on, #3640) are
// not taken: FLE keeps the Q8_0 rows beside the planes and computes whole exact rows with native_mmvq on them.  The exact rows of the list are summed in the order of
// FLE's native_q80_mma_kernel / native_small_q80_kernel (row_dot_native below; upstream's row_dot sums whole 32-value blocks and differs in the last bits), so a listed
// logit has the bits of the plain head and the two can be compared bit for bit (FLE_BASALT_KAND_PRUEF=1).  The input rows are read by plain loads (no __ldg), so no load of them can
// move above the wait for the quantizer.  q80p_vhead_thresholds is FLE's.
// FLE: q80c_* (the screen on 4 or 3 bits with a statistical margin, the exact rows from the Q8_0 rows spread over all blocks, the lists of the exact rows) is FLE's, after the kernels
// above it; screen_thresholds is the end of upstream's screen kernel, taken out so that both screens share it.
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q80p.cuh"
#include "basalt/kernels/q80p_coarse.cuh"
#include "smem_opt_in.cuh"
#include "basalt/kernels/q80p_dot.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include "basalt/log.hpp"

#include "fle_wurf.h"   // FLE: the noise of the draft layer's draw (include/fle_wurf.h)

namespace basalt::kernels {
namespace {

constexpr int WARP = 32, WPB = 8;
constexpr int VHIST = 1024;        // bins per column of the disjoint-chunk maximum histogram
constexpr float VBIN = 8.0f;       // bins per logit unit, centred on zero
constexpr int VTARGET = 2048;      // target disjoint warp-chunk maxima in the histogram (independent of SM count)
constexpr int kListCap = 1024;     // rows per block of the exact pass

struct Q80Block {
    half d;
    int8_t qs[32];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80Block) == 34 && sizeof(Q81Block) == 36);

struct VScratch {   // the screen's last block clears the histogram and the counter for the next call
    unsigned hist[8][VHIST];
    float thr[8];
    unsigned done;
};

// The warp's sums of v[0..M) (M a power of two, 2..16), scattered: lane L ends with the sum of v[(L / (32 / M)) % M].
// Each step trades half of the values with the lane `mask` away and keeps the half its bit selects.
template <int M>
__device__ __forceinline__ float sum_scatter(float (&v)[M], int lane) {
#pragma unroll
    for (int h = M / 2; h >= 1; h /= 2) {
        const int mask = 32 * h / M;
        const bool up = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < h; ++i) {
            const float send = up ? v[i] : v[i + h];
            v[i] = (up ? v[i + h] : v[i]) + __shfl_xor_sync(0xffffffff, send, mask);
        }
    }
    float r = v[0];
#pragma unroll
    for (int mask = 16 / M; mask >= 1; mask /= 2) r += __shfl_xor_sync(0xffffffff, r, mask);
    return r;
}

// FLE: a screened logit's margin from its variance times sigma^2, a little more than the root for the rounding of the sums on both sides
__device__ __forceinline__ float margin(float var) { return fmaf(sqrtf(var), 1.0001f, 1e-5f); }

// ---- the layout

// One block of NB threads per row: the row is read whole, then written back in the other layout.
template <int NB>
__global__ void __launch_bounds__(NB) q80p_pack_kernel(uint8_t* __restrict__ w) {
    uint8_t* row = w + (size_t) blockIdx.x * q80p::row_bytes(NB);
    const int b = threadIdx.x;
    const Q80Block* src = reinterpret_cast<const Q80Block*>(row) + b;
    const uint16_t d = *reinterpret_cast<const uint16_t*>(&src->d);
    uint8_t u[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) u[i] = (uint8_t) src->qs[i] ^ 0x80u;
    __syncthreads();
    uint32_t nib[4], top[2], low[2];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t x = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            x |= ((uint32_t) ((u[8 * p + j] >> 2) & 15u) | ((uint32_t) ((u[8 * p + 4 + j] >> 2) & 15u) << 4)) << (8 * j);
        nib[p] = x;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t t = 0, l = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t v = u[16 * h + 4 * k + j];
                t |= (v >> 6) << (8 * j + 2 * k);
                l |= (v & 3u) << (8 * j + 2 * k);
            }
        top[h] = t;
        low[h] = l;
    }
    reinterpret_cast<uint16_t*>(row + q80p::kScales)[b] = d;
    reinterpret_cast<uint4*>(row + q80p::nib_at(NB))[b] = make_uint4(nib[0], nib[1], nib[2], nib[3]);
    reinterpret_cast<uint2*>(row + q80p::top_at(NB))[b] = make_uint2(top[0], top[1]);
    reinterpret_cast<uint2*>(row + q80p::low_at(NB))[b] = make_uint2(low[0], low[1]);
}

// FLE: the logit of one row in the order of native_q80_mma_kernel (= native_small_q80_kernel's one-row layout): the reference thread tid = 32 y + L adds the terms
// d_w * d_x * float(dot of 8 values) of the blocks 8 y + L / 4 (+ 32, ...), values 8 (L % 4) .., in ascending block order; the four y are added in order, then warp_sum's
// butterfly over L (16, 8, 4, 2, 1).  Here lane b holds the blocks b, b + 32, .. whole, i.e. the reference threads y = b / 8, L = 4 (b % 8) + q for q = 0..3: it adds
// their chains, the y are gathered by shuffles, and the butterfly's steps 16, 8, 4 are xor steps 4, 2, 1 of the lanes' b % 8, its steps 2, 1 lie inside a lane.
// Every lane ends with the logit.
template <int NB, int NC>
__device__ __forceinline__ void row_dot_native(const q80p::BlockRow<NB>& r, const int4* __restrict__ xe, int lane, float (&out)[NC]) {
    float acc[NC][4];
#pragma unroll
    for (int j = 0; j < NC; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[j][q] = 0.0f;
#pragma unroll
    for (int i = 0; i < q80p::kBlk<NB>; ++i) {
        const int b = lane + 32 * i;
        if (b < NB) {
            const uint32_t nib[4] = {r.nib[i].x, r.nib[i].y, r.nib[i].z, r.nib[i].w};
            const uint32_t tp[2] = {r.top[i].x, r.top[i].y}, lw[2] = {r.low[i].x, r.low[i].y};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int v0, v1;
                q80p::codes(nib[q], tp[q >> 1], lw[q >> 1], q, v0, v1);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4 e = xe[((size_t) j * NB + b) * 4 + q];
                    int sumi = DP4A(v0, e.x, 0);
                    sumi = DP4A(v1, e.y, sumi);
                    acc[j][q] += r.d[i] * __int_as_float(e.z) * float(sumi);   // the expression of q80_mma_body
                }
            }
        }
    }
    const int g = lane & 7;
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float x[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float v = __shfl_sync(0xffffffffu, acc[j][q], g);
            v = v + __shfl_sync(0xffffffffu, acc[j][q], 8 + g);
            v = v + __shfl_sync(0xffffffffu, acc[j][q], 16 + g);
            v = v + __shfl_sync(0xffffffffu, acc[j][q], 24 + g);
            v = v + __shfl_xor_sync(0xffffffffu, v, 4);
            v = v + __shfl_xor_sync(0xffffffffu, v, 2);
            x[q] = v + __shfl_xor_sync(0xffffffffu, v, 1);
        }
        const float r2a = x[0] + x[2], r2b = x[1] + x[3];
        out[j] = r2a + r2b;
    }
}

template <int NB>
__device__ __forceinline__ void load_xe(const Q81Block* x, int ncols, int4* __restrict__ xe) {
    for (int i = threadIdx.x; i < ncols * NB * 4; i += blockDim.x) {
        const Q81Block* blk = x + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = *reinterpret_cast<const unsigned*>(&blk->ds);
        xe[i] = make_int4(q8[0], q8[1], __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
}

// The exact pass.  Every row and column (k null or 0): one resident wave walks the rows, a warp per row, the next row
// loaded while this one is computed.  Otherwise a slice of rows per block: the (row, column) pairs whose upper bound in
// y reaches the column's threshold, a warp per listed row.
template <int NB, int NC>
__global__ void __launch_bounds__(WPB * WARP) q80p_rows_kernel(const uint8_t* __restrict__ w,
                                                               const Q81Block* x, float* __restrict__ y,
                                                               int n_out, int n_scr, int per_block,
                                                               const int* __restrict__ k,
                                                               const VScratch* __restrict__ vs) {
    extern __shared__ __align__(16) int4 xe[];
    __shared__ uint32_t list[kListCap];
    __shared__ int cnt;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = blockIdx.x * per_block, r1 = min(n_scr, r0 + per_block);   // the listed rows: the screened ones
    const int keep = k != nullptr ? __ldg(k) : 0;   // set before the launch
    constexpr size_t RB = q80p::row_bytes(NB);
    q80p::BlockRow<NB> cur, nxt;
    if (keep == 0) {
        const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
        if (row0 < n_out) q80p::row_load<false, NB>(w + (size_t) row0 * RB, lane, cur);   // weights: before the wait
        pdl_wait();
        load_xe<NB>(x, NC, xe);
        __syncthreads();
        for (int row = row0; row < n_out; row += stride) {
            if (row + stride < n_out) q80p::row_load<false, NB>(w + (size_t) (row + stride) * RB, lane, nxt);
            float v[NC];
            row_dot_native<NB, NC>(cur, xe, lane, v);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) y[(size_t) j * n_out + row] = v[j];
            cur = nxt;
        }
        return;
    }
    pdl_wait();
    load_xe<NB>(x, NC, xe);
    if (tid == 0) cnt = 0;
    __syncthreads();
    {
        float thr[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) thr[j] = __ldcg(&vs->thr[j]);
        for (int i = tid; i < r1 - r0; i += blockDim.x) {
            uint32_t m = 0u;
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (!(__ldcg(y + (size_t) j * n_out + r0 + i) < thr[j])) m |= 1u << j;   // NaN: scored
            if (m != 0u) list[atomicAdd(&cnt, 1)] = (uint32_t) i | m << 16;
        }
    }
    __syncthreads();
    const int n = cnt;
    if (warp < n) q80p::row_load<false, NB>(w + (size_t) (r0 + (int) (list[warp] & 0xffffu)) * RB, lane, cur);
    for (int i = warp; i < n; i += WPB) {
        if (i + WPB < n) q80p::row_load<false, NB>(w + (size_t) (r0 + (int) (list[i + WPB] & 0xffffu)) * RB, lane, nxt);
        float v[NC];
        row_dot_native<NB, NC>(cur, xe, lane, v);
        const uint32_t e = list[i];
        const int r = r0 + (int) (e & 0xffffu);
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (lane == j && ((e >> (16 + j)) & 1u)) y[(size_t) j * n_out + r] = v[j];
        cur = nxt;
    }
}

// ---- the screen

// Lane L takes blocks L, L + 32, ... of a row (below NB): their scales and bits 2..7.
template <int NB>
struct ScreenRow {
    static constexpr int N = (NB + 31) / 32;
    uint4 nib[N];
    uint2 top[N];
    float d[N];
};
template <int NB>
__device__ __forceinline__ void screen_load(const uint8_t* __restrict__ row, int lane, ScreenRow<NB>& r) {
#pragma unroll
    for (int i = 0; i < ScreenRow<NB>::N; ++i) {
        const int b = lane + 32 * i;
        if (b < NB) {
            r.nib[i] = __ldcs(reinterpret_cast<const uint4*>(row + q80p::nib_at(NB)) + b);
            r.top[i] = __ldcs(reinterpret_cast<const uint2*>(row + q80p::top_at(NB)) + b);
            r.d[i] = __half2float(__ldcs(reinterpret_cast<const half*>(row + q80p::kScales) + b));
        }
    }
}

// Flush one warp's disjoint chunk of rows' per-column maximum lower bounds into the histogram and reset lmax.
template <int NC>
__device__ __forceinline__ void emit_screen_max(float (&lmax)[NC], const int* bad, int lane, VScratch* vs) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {   // the lanes holding column j share its maximum
        float m = lmax[j];
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (lane == 0 && !bad[j] && m > __int_as_float(0xff800000)) {
            m = fminf(fmaxf(m, -1000.0f), 1000.0f);
            const int bin = min(VHIST - 1, max(0, (int) floorf(m * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[j][bin], 1u);
        }
        lmax[j] = __int_as_float(0xff800000);
    }
}

// The last block's end of a screen: the columns' thresholds from the histogram of the chunk maxima, which is cleared for the next call.
template <int NC>
__device__ __forceinline__ void screen_thresholds(VScratch* __restrict__ vs, const int* bad, int keep, int warp, int lane) {
    const unsigned want = (unsigned) min(max(keep, 1), kQ80pKeepMax);
    for (int c = warp; c < NC; c += WPB) {
        unsigned v[VHIST / 32], tot[VHIST / 32];   // lane l of row i: bin 32 i + l
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)   // fewer than K maxima, the lowest bin, or a column without finite scales: every row
            vs->thr[c] = bin > 0 && !bad[c] ? (float) (bin - VHIST / 2) / VBIN : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
}

// Every screened row's upper bound into y (rows [0, n_scr); the entries of the rows past it -inf); each warp flushes
// disjoint row-chunk maximum lower bounds to the histogram, and the last block turns the histogram into the columns'
// thresholds: the lower edge of the bin holding the K-th largest chunk maximum, at or below the K-th largest lower
// bound and so at or below the K-th largest exact logit.  Warps and chunks hold disjoint rows, so their maxima are K
// distinct rows' bounds even on GPUs with fewer than K active blocks.
template <int NB, int NC>
__global__ void __launch_bounds__(WPB * WARP) q80p_screen_kernel(const uint8_t* __restrict__ w,
                                                                 const Q81Block* x, float* __restrict__ y,
                                                                 int n_out, int n_scr, const int* __restrict__ k,
                                                                 VScratch* __restrict__ vs) {
    __shared__ __align__(16) int4 sy[NC][2][NB];   // a column's codes per block, in two halves
    __shared__ __align__(16) float4 sc[NC][NB];    // {4 d, -31.625 sum q, 1.5 d sum |q|, 0}
    __shared__ int bad[NC];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);   // set before the launch
    const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
    constexpr size_t RB = q80p::row_bytes(NB);
    ScreenRow<NB> cur;
    if (keep != 0 && row0 < n_scr) screen_load<NB>(w + (size_t) row0 * RB, lane, cur);   // weights: before the wait
    pdl_wait();
    if (keep == 0) return;   // the exact pass takes every row
    if (tid < NC) bad[tid] = 0;
    __syncthreads();
    for (int i = tid; i < NC * NB; i += blockDim.x) {
        const int j = i / NB, b = i % NB;
        const Q81Block* blk = x + (size_t) j * NB + b;
        const int* q = reinterpret_cast<const int*>(blk->qs);
        int v[8], sum = 0;
        unsigned sabs = 0u;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            v[t] = q[t];
            sum = DP4A(v[t], 0x01010101, sum);
            sabs = __dp4a((unsigned) __vabs4((unsigned) v[t]), 0x01010101u, sabs);   // |-128| counts 128
        }
        const unsigned dsb = *reinterpret_cast<const unsigned*>(&blk->ds);
        const float d = __low2float(*reinterpret_cast<const half2*>(&dsb));
        sy[j][0][b] = make_int4(v[0], v[1], v[2], v[3]);
        sy[j][1][b] = make_int4(v[4], v[5], v[6], v[7]);
        sc[j][b] = make_float4(4.0f * d, -31.625f * (float) sum, 1.5f * d * (float) sabs, 0.0f);
        if ((__float_as_uint(d) & 0x7f800000u) == 0x7f800000u) bad[j] = 1;   // not finite (a bit test: fast math)
    }
    __syncthreads();
    const int chunk = max(1, n_scr / VTARGET);
    int sub_cnt = 0;
    float lmax[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) lmax[j] = __int_as_float(0xff800000);
    for (int row = row0; row < n_scr; row += stride) {
        const int nrow = row + stride;
        ScreenRow<NB> nxt;
        if (nrow < n_scr) screen_load<NB>(w + (size_t) nrow * RB, lane, nxt);
        constexpr int P = NC <= 1 ? 1 : NC <= 2 ? 2 : NC <= 4 ? 4 : 8;   // the columns, padded to a power of two
        float v[2 * P];   // c of each column, then its half-width
#pragma unroll
        for (int j = 0; j < 2 * P; ++j) v[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < ScreenRow<NB>::N; ++i) {
            const int b = lane + 32 * i;
            if (b < NB) {
                const uint32_t nb[4] = {cur.nib[i].x, cur.nib[i].y, cur.nib[i].z, cur.nib[i].w};
                const uint32_t tp[2] = {cur.top[i].x, cur.top[i].y};
                uint32_t h[8];
#pragma unroll
                for (int p = 0; p < 4; ++p) q80p::hi6(nb[p], tp[p >> 1], p, h[2 * p], h[2 * p + 1]);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4 a = sy[j][0][b], e = sy[j][1][b];
                    int u = 0;
                    u = DP4A((int) h[0], a.x, u);
                    u = DP4A((int) h[1], a.y, u);
                    u = DP4A((int) h[2], a.z, u);
                    u = DP4A((int) h[3], a.w, u);
                    u = DP4A((int) h[4], e.x, u);
                    u = DP4A((int) h[5], e.y, u);
                    u = DP4A((int) h[6], e.z, u);
                    u = DP4A((int) h[7], e.w, u);
                    const float4 f = sc[j][b];
                    v[j] = fmaf(cur.d[i] * f.x, (float) u + f.y, v[j]);   // (float) u + f.y is exact
                    v[P + j] = fmaf(cur.d[i], f.z, v[P + j]);
                }
            }
        }
        // lane L holds c of column (L / (16 / P)) % P when L < 16, and lane L + 16 its half-width
        const float cs = sum_scatter<2 * P>(v, lane);
        const float ws = __shfl_xor_sync(0xffffffff, cs, 16);
        const int col = (lane / (16 / P)) % P;
        // the rounding of both sides is far inside the 1/16 margin (see the header)
        const float m = fmaf(ws, 1.0625f, 1e-6f);
        if (lane < 16 && lane % (16 / P) == 0 && col < NC) y[(size_t) col * n_out + row] = cs + m;
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (col == j && lane < 16) lmax[j] = fmaxf(lmax[j], cs - m);
        cur = nxt;
        if (++sub_cnt == chunk) {
            emit_screen_max<NC>(lmax, bad, lane, vs);
            sub_cnt = 0;
        }
    }
    if (sub_cnt > 0) emit_screen_max<NC>(lmax, bad, lane, vs);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(&vs->done, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    screen_thresholds<NC>(vs, bad, keep, warp, lane);
}

// ---- FLE's coarse form: the screen on 4 or 3 bits a code with a statistical margin, the exact rows from the Q8_0 rows, spread over all blocks (see the header)

template <int BITS, int NB>
__global__ void __launch_bounds__(NB) q80c_pack_kernel(const uint8_t* __restrict__ rows, uint8_t* __restrict__ coarse) {
    const Q80Block* src = reinterpret_cast<const Q80Block*>(rows + (size_t) blockIdx.x * q80p::row_bytes(NB)) + threadIdx.x;
    uint8_t* row = coarse + (size_t) blockIdx.x * q80c::row_bytes(NB, BITS);
    uint8_t u[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) u[i] = (uint8_t) src->qs[i] ^ 0x80u;
    reinterpret_cast<uint16_t*>(row)[threadIdx.x] = *reinterpret_cast<const uint16_t*>(&src->d);
    q80c::Row<BITS, NB>::store(row, threadIdx.x, u);
}

// As q80p_screen_kernel: every row's upper bound c + m into y, disjoint chunks' maxima of c - m into the histogram, the last block sets the thresholds and clears the lists' heads
// for the exact pass.  c takes the dropped bits at the middle of their cell, m = sigma standard deviations of what that leaves out.
template <int BITS, int NB, int NC>
__global__ void __launch_bounds__(WPB * WARP) q80c_screen_kernel(const uint8_t* __restrict__ w, const Q81Block* x, float* __restrict__ y, int n_out,
                                                                 const int* __restrict__ k, VScratch* __restrict__ vs, Q80pLists* __restrict__ lists, float var_k) {
    using CRow = q80c::Row<BITS, NB>;
    __shared__ __align__(16) int4 sy[NC][2][NB];   // a column's codes per block, in two halves
    __shared__ __align__(16) float4 sc[NC][NB];    // {cell d, (mid / cell) sum q, var_k d^2 sum q^2, 0}
    __shared__ int bad[NC];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);   // set before the launch
    const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
    constexpr size_t RB = q80c::row_bytes(NB, BITS);
    CRow cur;
    if (keep != 0 && row0 < n_out) {   // weights: before the wait
#pragma unroll
        for (int i = 0; i < CRow::N; ++i)
            if (lane + 32 * i < NB) cur.load(w + (size_t) row0 * RB, i, lane + 32 * i);
    }
    pdl_wait();
    if (keep == 0) return;   // the exact pass takes every row
    if (tid < NC) bad[tid] = 0;
    __syncthreads();
    for (int i = tid; i < NC * NB; i += blockDim.x) {
        const int j = i / NB, b = i % NB;
        const Q81Block* blk = x + (size_t) j * NB + b;
        const int* q = reinterpret_cast<const int*>(blk->qs);
        int v[8], sum = 0, sq = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            v[t] = q[t];
            sum = DP4A(v[t], 0x01010101, sum);
            sq = DP4A(v[t], v[t], sq);
        }
        const unsigned dsb = *reinterpret_cast<const unsigned*>(&blk->ds);
        const float d = __low2float(*reinterpret_cast<const half2*>(&dsb));
        sy[j][0][b] = make_int4(v[0], v[1], v[2], v[3]);
        sy[j][1][b] = make_int4(v[4], v[5], v[6], v[7]);
        sc[j][b] = make_float4((float) q80c::kCell<BITS> * d, q80c::kMid<BITS> / (float) q80c::kCell<BITS> * (float) sum, var_k * d * d * (float) sq, 0.0f);
        if ((__float_as_uint(d) & 0x7f800000u) == 0x7f800000u) bad[j] = 1;   // not finite (a bit test: fast math)
    }
    __syncthreads();
    const int chunk = max(1, n_out / VTARGET);
    int sub_cnt = 0;
    float lmax[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) lmax[j] = __int_as_float(0xff800000);
    for (int row = row0; row < n_out; row += stride) {
        const int nrow = row + stride;
        CRow nxt;
        if (nrow < n_out) {
#pragma unroll
            for (int i = 0; i < CRow::N; ++i)
                if (lane + 32 * i < NB) nxt.load(w + (size_t) nrow * RB, i, lane + 32 * i);
        }
        constexpr int P = NC <= 1 ? 1 : NC <= 2 ? 2 : NC <= 4 ? 4 : 8;   // the columns, padded to a power of two
        float v[2 * P];   // c of each column, then its variance times sigma^2
#pragma unroll
        for (int j = 0; j < 2 * P; ++j) v[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < CRow::N; ++i) {
            const int b = lane + 32 * i;
            if (b < NB) {
                uint32_t h[8];
                cur.codes(i, h);
                const float d2 = cur.d[i] * cur.d[i];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4 a = sy[j][0][b], e = sy[j][1][b];
                    int u = 0;
                    u = DP4A((int) h[0], a.x, u);
                    u = DP4A((int) h[1], a.y, u);
                    u = DP4A((int) h[2], a.z, u);
                    u = DP4A((int) h[3], a.w, u);
                    u = DP4A((int) h[4], e.x, u);
                    u = DP4A((int) h[5], e.y, u);
                    u = DP4A((int) h[6], e.z, u);
                    u = DP4A((int) h[7], e.w, u);
                    const float4 f = sc[j][b];
                    v[j] = fmaf(cur.d[i] * f.x, (float) u + f.y, v[j]);   // (float) u + f.y is exact: below 2^17 with at most 6 fractional bits
                    v[P + j] = fmaf(d2, f.z, v[P + j]);
                }
            }
        }
        // lane L holds c of column (L / (16 / P)) % P when L < 16, and lane L + 16 its variance
        const float cs = sum_scatter<2 * P>(v, lane);
        const float ws = __shfl_xor_sync(0xffffffff, cs, 16);
        const int col = (lane / (16 / P)) % P;
        if (lane < 16) {
            const float m = margin(ws);
            if (lane % (16 / P) == 0 && col < NC) y[(size_t) col * n_out + row] = cs + m;
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (col == j) lmax[j] = fmaxf(lmax[j], cs - m);
        }
        cur = nxt;
        if (++sub_cnt == chunk) {
            emit_screen_max<NC>(lmax, bad, lane, vs);
            sub_cnt = 0;
        }
    }
    if (sub_cnt > 0) emit_screen_max<NC>(lmax, bad, lane, vs);
    pdl_launch_dependents();   // the exact pass may take its places from here on; it waits for this grid (pdl_wait) before it reads anything but constants
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(&vs->done, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    screen_thresholds<NC>(vs, bad, keep, warp, lane);
    if (tid < 8) lists->n[tid] = 0, lists->nan[tid] = 0;
    if (tid == 0) lists->worst = 0;
}

// A lane's blocks lane + 32 i of a Q8_0 row: the nine aligned words that hold a block's 34 bytes (an even block starts on a word, an odd one two bytes into it).
template <int NB>
struct RawRow {
    uint32_t w[q80p::kBlk<NB>][9];
};
template <int NB>
__device__ __forceinline__ void raw_load(const uint8_t* __restrict__ row, int lane, RawRow<NB>& r) {
#pragma unroll
    for (int i = 0; i < q80p::kBlk<NB>; ++i) {
        const int b = lane + 32 * i;
        if (b < NB) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(row + ((34 * b) & ~3));
#pragma unroll
            for (int t = 0; t < 9; ++t) r.w[i][t] = __ldg(p + t);
        }
    }
}

// row_dot_native on a raw row: the same terms in the same order, so the bits of the plain head; var: the squared margin of the row's screened value (xe's fourth words)
template <int NB, int NC>
__device__ __forceinline__ void raw_dot_native(const RawRow<NB>& r, const int4* __restrict__ xe, int lane, float (&out)[NC], float (&var)[NC]) {
    float acc[NC][4];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        var[j] = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[j][q] = 0.0f;
    }
    const bool odd = (lane & 1) != 0;
#pragma unroll
    for (int i = 0; i < q80p::kBlk<NB>; ++i) {
        const int b = lane + 32 * i;
        if (b < NB) {
            const uint32_t w0 = r.w[i][0];
            const float d = __half2float(__ushort_as_half((unsigned short) (odd ? w0 >> 16 : w0 & 0xffffu)));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t a0 = r.w[i][2 * q], a1 = r.w[i][2 * q + 1], a2 = r.w[i][2 * q + 2];
                const int v0 = (int) (odd ? a1 : (a0 >> 16) | (a1 << 16)), v1 = (int) (odd ? a2 : (a1 >> 16) | (a2 << 16));
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4 e = xe[((size_t) j * NB + b) * 4 + q];
                    int sumi = DP4A(v0, e.x, 0);
                    sumi = DP4A(v1, e.y, sumi);
                    acc[j][q] += d * __int_as_float(e.z) * float(sumi);   // the expression of q80_mma_body
                    if (q == 0) var[j] = fmaf(d * d, __int_as_float(e.w), var[j]);
                }
            }
        }
    }
    const int g = lane & 7;
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float x[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float v = __shfl_sync(0xffffffffu, acc[j][q], g);
            v = v + __shfl_sync(0xffffffffu, acc[j][q], 8 + g);
            v = v + __shfl_sync(0xffffffffu, acc[j][q], 16 + g);
            v = v + __shfl_sync(0xffffffffu, acc[j][q], 24 + g);
            v = v + __shfl_xor_sync(0xffffffffu, v, 4);
            v = v + __shfl_xor_sync(0xffffffffu, v, 2);
            x[q] = v + __shfl_xor_sync(0xffffffffu, v, 1);
        }
        const float r2a = x[0] + x[2], r2b = x[1] + x[3];
        out[j] = r2a + r2b;
        var[j] = q80p::chain_warp_sum(var[j]);
    }
}

// load_xe with a block's share of the squared margin in the fourth word of its first quarter
template <int NB>
__device__ __forceinline__ void load_xe_var(const Q81Block* x, int ncols, float var_k, int4* __restrict__ xe) {
    for (int i = threadIdx.x; i < ncols * NB * 4; i += blockDim.x) {
        const Q81Block* blk = x + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs);
        const int h = 2 * (i % 4);
        const unsigned dsb = *reinterpret_cast<const unsigned*>(&blk->ds);
        const float d = __low2float(*reinterpret_cast<const half2*>(&dsb));
        int sq = 0;
#pragma unroll
        for (int t = 0; t < 8; ++t) sq = DP4A(q8[t], q8[t], sq);
        xe[i] = make_int4(q8[h], q8[h + 1], __float_as_int(d), __float_as_int(var_k * d * d * (float) sq));
    }
}

// The exact pass on the Q8_0 rows.  k = 0: every row, one resident wave, a warp per row.  Otherwise the listed (row, column) pairs: block b looks at the groups of 8 rows b, b + grid,
// b + 2 grid, ... (a group's screened values are one 32-byte sector), so the frequent tokens with their neighbouring low ids are spread over all blocks.  Each listed logit goes to y
// and, as a key, to its column's list; the block takes its room in the lists at once.
template <int NB, int NC>
__global__ void __launch_bounds__(WPB * WARP) q80c_exact_kernel(const uint8_t* __restrict__ w, const Q81Block* x, float* __restrict__ y, int n_out, const int* __restrict__ k,
                                                                const VScratch* __restrict__ vs, Q80pLists* __restrict__ lists, float var_k) {
    extern __shared__ __align__(16) int4 xe[];
    __shared__ uint32_t list[kListCap];   // row | column mask << 24
    __shared__ int cnt, own[8], base[8], wdev;   // rows listed; per column its entries, their first slot; the largest deviation
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);   // set before the launch
    constexpr size_t RB = q80p::row_bytes(NB);
    RawRow<NB> cur, nxt;
    float v[NC], var[NC];
    if (keep == 0) {
        const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
        if (row0 < n_out) raw_load<NB>(w + (size_t) row0 * RB, lane, cur);   // weights: before the wait
        pdl_wait();
        load_xe_var<NB>(x, NC, 0.0f, xe);
        __syncthreads();
        for (int row = row0; row < n_out; row += stride) {
            if (row + stride < n_out) raw_load<NB>(w + (size_t) (row + stride) * RB, lane, nxt);
            raw_dot_native<NB, NC>(cur, xe, lane, v, var);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) y[(size_t) j * n_out + row] = v[j];
            cur = nxt;
        }
        return;
    }
    pdl_wait();
    load_xe_var<NB>(x, NC, var_k, xe);
    if (tid == 0) cnt = 0, wdev = 0;
    if (tid < 8) own[tid] = 0;
    __syncthreads();
    {
        float thr[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) thr[j] = __ldcg(&vs->thr[j]);
        const int groups = (n_out + 7) / 8;
        for (int i = tid;; i += WPB * WARP) {
            const int g = (int) blockIdx.x + (i >> 3) * (int) gridDim.x;
            if (g >= groups) break;
            const int row = 8 * g + (i & 7);
            if (row >= n_out) break;   // the last group; the thread's next group would lie past it
            uint32_t m = 0u;
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (!(__ldcg(y + (size_t) j * n_out + row) < thr[j])) {   // NaN: scored
                    m |= 1u << j;
                    atomicAdd(&own[j], 1);
                }
            if (m != 0u) list[atomicAdd(&cnt, 1)] = (uint32_t) row | m << 24;
        }
    }
    __syncthreads();
    const int n = cnt;
    if (tid < NC) {
        const int c = own[tid];
        base[tid] = c > 0 ? atomicAdd(&lists->n[tid], c) : 0;
        own[tid] = 0;
    }
    __syncthreads();
    unsigned long long* keys = q80p_list_keys(lists);
    float dev = 0.0f;
    if (warp < n) raw_load<NB>(w + (size_t) (list[warp] & 0xffffffu) * RB, lane, cur);
    for (int i = warp; i < n; i += WPB) {
        if (i + WPB < n) raw_load<NB>(w + (size_t) (list[i + WPB] & 0xffffffu) * RB, lane, nxt);
        raw_dot_native<NB, NC>(cur, xe, lane, v, var);
        const uint32_t e = list[i];
        const int row = (int) (e & 0xffffffu);
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (lane == j && ((e >> (24 + j)) & 1u)) {
                float* p = y + (size_t) j * n_out + row;
                const float m = margin(var[j]);
                const float t = fabsf(v[j] - (__ldcg(p) - m)) / m;   // |exact - screened| in margins
                if (t > dev) dev = t;                                 // (a NaN is no finding)
                *p = v[j];
                const unsigned u = __float_as_uint(v[j]);
                if ((u & 0x7fffffffu) > 0x7f800000u) lists->nan[j] = 1;
                keys[(size_t) j * n_out + base[j] + atomicAdd(&own[j], 1)] = q80p_list_key(u, row);
            }
        cur = nxt;
    }
    if (lane < NC && dev > 0.0f) atomicMax(&wdev, __float_as_int(dev));   // positive floats order as their bits
    __syncthreads();
    if (tid == 0 && wdev != 0) atomicMax(&lists->worst, wdev);
}

// ---- FLE: the draft layer's shortlist head (see the header): the coarse screen of one column whose scores carry the draw's noise, then the exact rows

constexpr int kWBlocks = 2048;       // blocks of the screen at most
constexpr float kWTief = -3.0e38f;   // below every score (a finite number: fast math)
constexpr float kWRand = 2e-3f;      // added to the score margins: rounding of the noise, which this file computes with fast math and the draw without
constexpr float kWNah = 4.0f;       // rows up to this many logits behind the best one are scored exactly too: they carry the softmax the stop rule reads
struct WTeil { float s1, s2, v; };   // a block's two largest lower scores and its largest lower logit
struct WScratch {
    Q80wStand stand;
    float thr_s, thr_v;
    unsigned done, leer;
    WTeil teil[kWBlocks];
    // float m[n_max] follows: the rows' margins
};
__device__ __forceinline__ void w_zwei(float& a1, float& a2, float b1, float b2) {
    if (b1 > a1) { a2 = fmaxf(a1, b2); a1 = b1; }
    else a2 = fmaxf(a2, b1);
}

template <int BITS, int NB>
__global__ void __launch_bounds__(WPB * WARP) q80w_screen_kernel(const uint8_t* __restrict__ w, const Q81Block* x, const int* ids, float* y, int n_out, float inv_td,
                                                                 unsigned long long key, bool noise, WScratch* ws, float* mr, float var_k) {
    using CRow = q80c::Row<BITS, NB>;
    __shared__ __align__(16) int4 sy[2][NB];
    __shared__ __align__(16) float4 sc[NB];   // as q80c_screen_kernel's
    __shared__ WTeil t[WPB * WARP];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
    constexpr size_t RB = q80c::row_bytes(NB, BITS);
    CRow cur;
    if (row0 < n_out) {   // weights: before the wait
#pragma unroll
        for (int i = 0; i < CRow::N; ++i)
            if (lane + 32 * i < NB) cur.load(w + (size_t) row0 * RB, i, lane + 32 * i);
    }
    pdl_wait();
    for (int b = tid; b < NB; b += WPB * WARP) {
        const int* q = reinterpret_cast<const int*>(x[b].qs);
        int v[8], sum = 0, sq = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = q[i];
            sum = DP4A(v[i], 0x01010101, sum);
            sq = DP4A(v[i], v[i], sq);
        }
        const unsigned dsb = *reinterpret_cast<const unsigned*>(&x[b].ds);
        const float d = __low2float(*reinterpret_cast<const half2*>(&dsb));
        sy[0][b] = make_int4(v[0], v[1], v[2], v[3]);
        sy[1][b] = make_int4(v[4], v[5], v[6], v[7]);
        sc[b] = make_float4((float) q80c::kCell<BITS> * d, q80c::kMid<BITS> / (float) q80c::kCell<BITS> * (float) sum, var_k * d * d * (float) sq, 0.0f);
    }
    __syncthreads();
    WTeil a{kWTief, kWTief, kWTief};
    for (int row = row0; row < n_out; row += stride) {
        const int nrow = row + stride;
        CRow nxt;
        if (nrow < n_out) {
#pragma unroll
            for (int i = 0; i < CRow::N; ++i)
                if (lane + 32 * i < NB) nxt.load(w + (size_t) nrow * RB, i, lane + 32 * i);
        }
        float v[2] = {0.0f, 0.0f};   // c and its variance times sigma^2
#pragma unroll
        for (int i = 0; i < CRow::N; ++i) {
            const int b = lane + 32 * i;
            if (b < NB) {
                uint32_t h[8];
                cur.codes(i, h);
                const int4 p = sy[0][b], e = sy[1][b];
                int u = 0;
                u = DP4A((int) h[0], p.x, u);
                u = DP4A((int) h[1], p.y, u);
                u = DP4A((int) h[2], p.z, u);
                u = DP4A((int) h[3], p.w, u);
                u = DP4A((int) h[4], e.x, u);
                u = DP4A((int) h[5], e.y, u);
                u = DP4A((int) h[6], e.z, u);
                u = DP4A((int) h[7], e.w, u);
                const float4 f = sc[b];
                v[0] = fmaf(cur.d[i] * f.x, (float) u + f.y, v[0]);
                v[1] = fmaf(cur.d[i] * cur.d[i], f.z, v[1]);
            }
        }
        const float cs = sum_scatter<2>(v, lane);   // lanes 0..15: c, 16..31: its variance
        const float vs = __shfl_xor_sync(0xffffffff, cs, 16);
        if (lane == 0) {
            const float m = margin(vs), lo = cs - m;
            y[row] = cs;
            mr[row] = m;
            const float s = noise ? lo * inv_td + fle_wurf_gumbel(key, (uint32_t) ids[row]) : lo;
            w_zwei(a.s1, a.s2, s, kWTief);
            a.v = fmaxf(a.v, lo);
        }
        cur = nxt;
    }
    pdl_launch_dependents();   // the exact rows' kernel waits for this grid (pdl_wait) before it reads anything
    if (lane == 0) t[warp] = a;
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < WPB; ++i) {
            w_zwei(a.s1, a.s2, t[i].s1, t[i].s2);
            a.v = fmaxf(a.v, t[i].v);
        }
        ws->teil[blockIdx.x] = a;
        __threadfence();
        last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;   // back to 0 for the next call
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    a = WTeil{kWTief, kWTief, kWTief};
    for (int i = tid; i < (int) gridDim.x; i += WPB * WARP) {
        const float s1 = __ldcg(&ws->teil[i].s1), s2 = __ldcg(&ws->teil[i].s2), v = __ldcg(&ws->teil[i].v);
        w_zwei(a.s1, a.s2, s1, s2);
        a.v = fmaxf(a.v, v);
    }
    t[tid] = a;
    __syncthreads();
    for (int o = WPB * WARP / 2; o > 0; o >>= 1) {
        if (tid < o) {
            w_zwei(t[tid].s1, t[tid].s2, t[tid + o].s1, t[tid + o].s2);
            t[tid].v = fmaxf(t[tid].v, t[tid + o].v);
        }
        __syncthreads();
    }
    if (tid == 0) {
        ws->thr_s = t[0].s2 - kWRand;
        ws->thr_v = t[0].v - kWNah;
        ws->stand.n += 1u;
    }
}

template <int NB>
__global__ void __launch_bounds__(WPB * WARP) q80w_exact_kernel(const uint8_t* __restrict__ w, const Q81Block* x, const int* ids, float* y, int n_out, float inv_td,
                                                                unsigned long long key, bool noise, WScratch* ws, const float* mr) {
    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ int list[kListCap];
    __shared__ int cnt, wdev;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr size_t RB = q80p::row_bytes(NB);
    pdl_wait();
    load_xe_var<NB>(x, 1, 0.0f, xe);
    if (tid == 0) cnt = 0, wdev = 0;
    __syncthreads();
    {   // the groups of 8 rows b, b + grid, b + 2 grid, ... as in q80c_exact_kernel
        const float thr_s = __ldcg(&ws->thr_s), thr_v = __ldcg(&ws->thr_v);
        const int groups = (n_out + 7) / 8;
        for (int i = tid;; i += WPB * WARP) {
            const int g = (int) blockIdx.x + (i >> 3) * (int) gridDim.x;
            if (g >= groups) break;
            const int row = 8 * g + (i & 7);
            if (row >= n_out) break;
            const float up = __ldcg(y + row) + __ldcg(mr + row);
            bool nimm = !(up < thr_v);
            if (!nimm) nimm = !((noise ? up * inv_td + fle_wurf_gumbel(key, (uint32_t) ids[row]) : up) < thr_s);
            if (nimm) list[atomicAdd(&cnt, 1)] = row;
        }
    }
    __syncthreads();
    const int n = cnt;
    pdl_launch_dependents();   // the draw may take its places; it waits for this grid
    RawRow<NB> cur, nxt;
    float v[1], var[1], dev = 0.0f;
    if (warp < n) raw_load<NB>(w + (size_t) list[warp] * RB, lane, cur);
    for (int i = warp; i < n; i += WPB) {
        if (i + WPB < n) raw_load<NB>(w + (size_t) list[i + WPB] * RB, lane, nxt);
        raw_dot_native<NB, 1>(cur, xe, lane, v, var);
        if (lane == 0) {
            const int row = list[i];
            const float t = fabsf(v[0] - __ldcg(y + row)) / __ldcg(mr + row);
            if (t > dev) dev = t;
            y[row] = v[0];
        }
        cur = nxt;
    }
    if (lane == 0 && dev > 0.0f) atomicMax(&wdev, __float_as_int(dev));   // positive floats order as their bits
    __syncthreads();
    if (tid == 0 && n > 0) {
        atomicAdd(&ws->stand.genau, (unsigned long long) n);
        if (wdev != 0) atomicMax(&ws->stand.worst, wdev);
    }
}

// ---- launches

// FLE: the draft head's grids: one resident wave of the screen, one block an SM for the exact rows
template <int BITS, int NB>
void launch_wurf(const void* rows, const void* coarse, const void* x, float* y, const int* ids, int n_out, float inv_td, unsigned long long key, bool noise, WScratch* ws, float var_k,
                 cudaStream_t s) {
    static std::atomic<int> grid[64][2];
    const int dev = opt_in_device("q80w");
    int screen = grid[dev][0].load(std::memory_order_relaxed), exact = grid[dev][1].load(std::memory_order_relaxed);
    if (screen == 0 || exact == 0) {
        int sms = 0, a = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, q80w_screen_kernel<BITS, NB>, WPB * WARP, 0);
        exact = sms > 0 ? sms : 1;
        screen = std::min(exact * (a > 0 ? a : 1), kWBlocks);
        grid[dev][0].store(screen, std::memory_order_relaxed);
        grid[dev][1].store(exact, std::memory_order_relaxed);
    }
    float* mr = (float*) (ws + 1);
    screen = std::min(screen, (n_out + WPB - 1) / WPB);
    launch_pdl(q80w_screen_kernel<BITS, NB>, dim3((unsigned) screen), dim3(WPB * WARP), 0, s, (const uint8_t*) coarse, (const Q81Block*) x, ids, y, n_out, inv_td, key, noise, ws, mr, var_k);
    const int groups = (n_out + 7) / 8, need = (groups + kListCap / 8 - 1) / (kListCap / 8);   // a block lists at most kListCap rows
    exact = std::min(std::max(exact, need), groups);
    launch_pdl(q80w_exact_kernel<NB>, dim3((unsigned) exact), dim3(WPB * WARP), 0, s, (const uint8_t*) rows, (const Q81Block*) x, ids, y, n_out, inv_td, key, noise, ws, (const float*) mr);
}

// One resident wave of each kernel: the screen's for eight columns at every column count (its blocks, so its thresholds,
// do not depend on the window's width), the exact pass's for its own column count.
template <int NB, int NC>
void grids(int& screen, int& rows) {
    static std::atomic<bool> set[64];
    static int g[64][2];
    const int dev = opt_in_device("q80p");
    if (!set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!set[dev].load(std::memory_order_relaxed)) {
            int sms = 0, a = 0, b = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, q80p_screen_kernel<NB, 8>, WPB * WARP, 0);
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, q80p_rows_kernel<NB, NC>, WPB * WARP,
                                                          (size_t) NC * NB * 4 * sizeof(int4));
            g[dev][0] = (sms > 0 ? sms : 1) * (a > 0 ? a : 1);
            g[dev][1] = (sms > 0 ? sms : 1) * (b > 0 ? b : 1);
            set[dev].store(true, std::memory_order_release);
        }
    }
    screen = g[dev][0];
    rows = g[dev][1];
}

template <int NB, int NC>
void launch(const void* w, const void* x, float* y, int n_out, int n_scr, const int* k, VScratch* vs, cudaStream_t s) {
    int screen = 0, grid = 0;
    grids<NB, NC>(screen, grid);
    if (k != nullptr)
        launch_pdl(q80p_screen_kernel<NB, NC>, dim3((unsigned) screen), dim3(WPB * WARP), 0, s, (const uint8_t*) w,
                   (const Q81Block*) x, y, n_out, n_scr, k, vs);
    if ((long long) grid * kListCap < n_out) grid = (n_out + kListCap - 1) / kListCap;
    const int per_block = (n_out + grid - 1) / grid;
    grid = (n_out + per_block - 1) / per_block;
    launch_pdl(q80p_rows_kernel<NB, NC>, dim3((unsigned) grid), dim3(WPB * WARP), (size_t) NC * NB * 4 * sizeof(int4), s,
               (const uint8_t*) w, (const Q81Block*) x, y, n_out, n_scr, per_block, k, (const VScratch*) vs);
}

// The coarse form's grids: one resident wave of the screen and of the exact pass, each for its own column count.
template <int BITS, int NB, int NC>
void launch_coarse(const void* rows, const void* coarse, const void* x, float* y, int n_out, const int* k, VScratch* vs, Q80pLists* lists, float var_k, cudaStream_t s) {
    static std::atomic<int> grid[64][2];
    const int dev = opt_in_device("q80c");
    int screen = grid[dev][0].load(std::memory_order_relaxed), exact = grid[dev][1].load(std::memory_order_relaxed);
    if (screen == 0 || exact == 0) {   // two threads that meet here store the same values
        int sms = 0, a = 0, b = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, q80c_screen_kernel<BITS, NB, NC>, WPB * WARP, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, q80c_exact_kernel<NB, NC>, WPB * WARP, (size_t) NC * NB * 4 * sizeof(int4));
        screen = (sms > 0 ? sms : 1) * (a > 0 ? a : 1);
        exact = (sms > 0 ? sms : 1) * (b > 0 ? b : 1);
        grid[dev][0].store(screen, std::memory_order_relaxed);
        grid[dev][1].store(exact, std::memory_order_relaxed);
    }
    launch_pdl(q80c_screen_kernel<BITS, NB, NC>, dim3((unsigned) screen), dim3(WPB * WARP), 0, s, (const uint8_t*) coarse, (const Q81Block*) x, y, n_out, k, vs, lists, var_k);
    // a block lists at most kListCap rows: its groups of 8
    const int groups = (n_out + 7) / 8, need = (groups + kListCap / 8 - 1) / (kListCap / 8);
    exact = std::min(std::max(exact, need), groups);
    launch_pdl(q80c_exact_kernel<NB, NC>, dim3((unsigned) exact), dim3(WPB * WARP), (size_t) NC * NB * 4 * sizeof(int4), s, (const uint8_t*) rows, (const Q81Block*) x, y, n_out, k,
               (const VScratch*) vs, lists, var_k);
}

template <int BITS, int NB>
void launch_coarse_cols(const void* rows, const void* coarse, const void* x, float* y, int n_out, int ncols, const int* k, VScratch* vs, Q80pLists* lists, float var_k,
                        cudaStream_t s) {
    switch (ncols) {
        case 1: launch_coarse<BITS, NB, 1>(rows, coarse, x, y, n_out, k, vs, lists, var_k, s); break;
        case 2: launch_coarse<BITS, NB, 2>(rows, coarse, x, y, n_out, k, vs, lists, var_k, s); break;
        case 3: launch_coarse<BITS, NB, 3>(rows, coarse, x, y, n_out, k, vs, lists, var_k, s); break;
        case 4: launch_coarse<BITS, NB, 4>(rows, coarse, x, y, n_out, k, vs, lists, var_k, s); break;
        case 5: launch_coarse<BITS, NB, 5>(rows, coarse, x, y, n_out, k, vs, lists, var_k, s); break;
        case 6: launch_coarse<BITS, NB, 6>(rows, coarse, x, y, n_out, k, vs, lists, var_k, s); break;
        case 7: launch_coarse<BITS, NB, 7>(rows, coarse, x, y, n_out, k, vs, lists, var_k, s); break;
        default: launch_coarse<BITS, NB, 8>(rows, coarse, x, y, n_out, k, vs, lists, var_k, s); break;
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <int NB>
void launch_cols(const void* w, const void* x, float* y, int n_out, int n_scr, int ncols, const int* k, VScratch* vs,
                 cudaStream_t s) {
    switch (ncols) {
        case 1: launch<NB, 1>(w, x, y, n_out, n_scr, k, vs, s); break;
        case 2: launch<NB, 2>(w, x, y, n_out, n_scr, k, vs, s); break;
        case 3: launch<NB, 3>(w, x, y, n_out, n_scr, k, vs, s); break;
        case 4: launch<NB, 4>(w, x, y, n_out, n_scr, k, vs, s); break;
        case 5: launch<NB, 5>(w, x, y, n_out, n_scr, k, vs, s); break;
        case 6: launch<NB, 6>(w, x, y, n_out, n_scr, k, vs, s); break;
        case 7: launch<NB, 7>(w, x, y, n_out, n_scr, k, vs, s); break;
        default: launch<NB, 8>(w, x, y, n_out, n_scr, k, vs, s); break;
    }
}

void dispatch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, const int* k, void* scratch,
              void* stream, const char* who, int n_scr) {
    if (!q80p_supported(n_in, ncols) || n_out <= 0 || !w || !x || !y || (k != nullptr && scratch == nullptr) ||
        n_scr <= 0 || n_scr > n_out) {
        basalt::log::error("basalt", "%s: unsupported shape (n_in %d, n_out %d, ncols %d)", who, n_in, n_out, ncols);
        std::exit(1);
    }
    const auto s = (cudaStream_t) stream;
    VScratch* vs = (VScratch*) scratch;
    launch_cols<64>(w, x, y, n_out, n_scr, ncols, k, vs, s);
    check(who);
}

}  // namespace

bool q80p_supported(int n_in, int ncols) { return n_in == 2048 && ncols >= 1 && ncols <= 8; }

void q80p_pack(void* rows, int n_in, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n_in != 2048) {
        basalt::log::error("basalt", "q80p_pack: n_in %d", n_in);
        std::exit(1);
    }
    q80p_pack_kernel<64><<<(unsigned) n, 64, 0, (cudaStream_t) stream>>>((uint8_t*) rows);
    check("q80p_pack");
}

size_t q80p_vhead_scratch_bytes() { return sizeof(VScratch); }

const float* q80p_vhead_thresholds(const void* scratch) { return ((const VScratch*) scratch)->thr; }

bool q80c_supported(int n_in, int bits) { return n_in == 2048 && (bits == 4 || bits == 3); }

size_t q80c_bytes(int n_in, int64_t n, int bits) { return (size_t) n * q80c::row_bytes(n_in / 32, bits); }

size_t q80c_list_bytes(int n_out) { return sizeof(Q80pLists) + (size_t) 8 * n_out * sizeof(unsigned long long); }

void q80c_pack(const void* rows, void* coarse, int n_in, int64_t n, int bits, void* stream) {
    if (n <= 0) return;
    if (!q80c_supported(n_in, bits) || !rows || !coarse) {
        basalt::log::error("basalt", "q80c_pack: n_in %d, %d bits", n_in, bits);
        std::exit(1);
    }
    if (bits == 4) q80c_pack_kernel<4, 64><<<(unsigned) n, 64, 0, (cudaStream_t) stream>>>((const uint8_t*) rows, (uint8_t*) coarse);
    else q80c_pack_kernel<3, 64><<<(unsigned) n, 64, 0, (cudaStream_t) stream>>>((const uint8_t*) rows, (uint8_t*) coarse);
    check("q80c_pack");
}

void q80c_vhead(const void* rows, const void* coarse, int bits, float sigma, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, const int* k, void* scratch,
                void* lists, void* stream) {
    if (!q80c_supported(n_in, bits) || ncols < 1 || ncols > 8 || n_out <= 0 || n_out >= 1 << 24 || !(sigma > 0.0f) || !rows || !coarse || !x_q8_1 || !y || !k || !scratch || !lists) {
        basalt::log::error("basalt", "q80c_vhead: unsupported call (n_in %d, n_out %d, ncols %d, %d bits, sigma %g)", n_in, n_out, ncols, bits, (double) sigma);
        std::exit(1);
    }
    const float var_k = q80c::cell_var(bits) * sigma * sigma;
    const auto s = (cudaStream_t) stream;
    if (bits == 4) launch_coarse_cols<4, 64>(rows, coarse, x_q8_1, y, n_out, ncols, k, (VScratch*) scratch, (Q80pLists*) lists, var_k, s);
    else launch_coarse_cols<3, 64>(rows, coarse, x_q8_1, y, n_out, ncols, k, (VScratch*) scratch, (Q80pLists*) lists, var_k, s);
    check("q80c_vhead");
}

size_t q80w_scratch_bytes(int n_max) { return sizeof(WScratch) + (size_t) n_max * sizeof(float); }

void q80w_head(const void* rows, const void* coarse, int bits, float sigma, const void* x_q8_1, float* y, const int* ids, int n_in, int n_out, float inv_td, unsigned long long key,
               bool noise, void* scratch, void* stream) {
    if (!q80c_supported(n_in, bits) || n_out <= 0 || n_out > kQ80wMaxRows || !(sigma > 0.0f) || !(inv_td > 0.0f) || !rows || !coarse || !x_q8_1 || !y || !ids || !scratch) {
        basalt::log::error("basalt", "q80w_head: unsupported call (n_in %d, n_out %d, %d bits, sigma %g)", n_in, n_out, bits, (double) sigma);
        std::exit(1);
    }
    const float var_k = q80c::cell_var(bits) * sigma * sigma;
    const auto s = (cudaStream_t) stream;
    if (bits == 4) launch_wurf<4, 64>(rows, coarse, x_q8_1, y, ids, n_out, inv_td, key, noise, (WScratch*) scratch, var_k, s);
    else launch_wurf<3, 64>(rows, coarse, x_q8_1, y, ids, n_out, inv_td, key, noise, (WScratch*) scratch, var_k, s);
    check("q80w_head");
}

void q80p_vhead(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, const int* k,
                void* scratch, void* stream) {
    if (k == nullptr) {
        basalt::log::error("basalt", "q80p_vhead: no list length");
        std::exit(1);
    }
    dispatch(weights, x_q8_1, y, n_in, n_out, ncols, k, scratch, stream, "q80p_vhead", n_out);
}

}  // namespace basalt::kernels
