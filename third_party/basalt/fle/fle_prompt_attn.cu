// fle_prompt_attn.cu - prefill in FLE, stage 3: the QSA prompt attention of a prompt chunk over FLE's q8_0 cells, as a query-tile block union.
//
// Adapted from Basalt src/models/qwen4exp/kernels/qsa_prompt_union.cu, qsa_prompt_union_tile.cuh and qsa_prompt_union_common.cuh @ cad2bacd (v0.10.0),
// which Basalt adapted from NInfer (src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/block_union.cu, tile.cuh, cache.cuh, compact.cuh); Apache License,
// Version 2.0 (licenses/LICENSE-Apache-2.0, NOTICE-basalt.md "Stage 3"), taken by decision Nr. 1977.  FLE's changes, all inside the marked section:
//   - the keys and values come from FLE's q8_0 cache rows (cell = position, `row_bytes` a cell, KV head h at h * 272 bytes: 8 ggml block_q8_0 of 34 bytes,
//     an fp16 scale per 32 values) instead of Basalt's paged int8 / fp16 pools: staged as 17 16-byte pieces a row, decoded to FP16 (d * q in fp32, rounded once);
//   - the union holds every block eight queries can select (no split-D fallback); the output is the ungated FP32 rows (FLE rotates V back and gates after);
//   - prefill_union_vrot_gate (FLE, MIT): FLE's V rotation undone (H64 / 8 in each block of 64, the decode path's butterflies), then the gate and FP16.
//   - FLE 2.2: MODE 1 and 2 of the kernel take the queries as FP16 rows and do the rotation, the gate and the FP16 rows in their own epilogue (the same operations in
//     the same order, so the same bits), so the ungated FP32 rows are never stored; MODE 0 is the kernel before that, with prefill_union_vrot_gate behind it.
//   - FLE 2.2: RowQ, rowq_last and rowq_emit as in Basalt's qsa_prompt_union_common.cuh (one counter a tile instead of one a row): the last of a row's CTAs also writes its
//     int8 image for the output projection.
//   - FLE 2.2: fle_prompt_attn_pair.cuh: the kernel with two warps a query (after Basalt's pull request #4021) and the union's order; here expand_blocks (the cells
//     unpacked as FP16 pairs, after Basalt's expand) and groups_of (the 16-key groups a query needs), which both kernels use.  Switches: see Wahl below.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/prefill/i8_rows.cuh"

namespace fle_basalt_pattn {
namespace {

using basalt::kernels::kStepCount;
using basalt::kernels::kStepWidth;

// FLE (MIT): the sigmoid gate of the decode path
__device__ __forceinline__ float gate_fast(float x, float raw) {
    float y;
    asm("{\n\t.reg .f32 t, e, d, r;\n\t"
        "mul.ftz.f32 t, %2, 0fBFB8AA3B;\n\t"
        "ex2.approx.ftz.f32 e, t;\n\t"
        "add.ftz.f32 d, e, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 r, d;\n\t"
        "mul.ftz.f32 %0, %1, r;\n\t}"
        : "=f"(y) : "f"(x), "f"(raw));
    return y;
}

// ===== BEGIN Apache-2.0 section (NInfer block-union sparse GQA via Basalt qsa_prompt_union*, adapted for FLE's q8_0 cells) =====
constexpr int UQ = 8;                 // queries per tile
constexpr int UHEADS = 8;             // query heads per KV head (the MMA's N)
constexpr int UWIN = 32768;           // blocks per bitmap window
constexpr int UWORDS = UWIN / 32;
constexpr int UCAP = 4128;            // FLE: every block eight queries of width <= 2051 cells can touch (8 x 514), so no tile falls back
constexpr int UFALLBACK = -1;

struct UnionBlock {
    int id;
    unsigned membership;   // bit 8 * (cell % 4) + query
};
struct UnionTile {
    int count;
    unsigned live;
    UnionBlock blocks[UCAP];
};

// The o-projection's int8 image of the gated rows (prefill/i8_rows.cuh), written in the epilogue in place of a quantize pass: a row (a query's 16 x 256 values) spans the KV
// heads' CTAs, so each CTA publishes its part's amax and the last of a tile's CTAs to finish rounds the whole rows (their other parts read back from L2).  codes null: off.
struct RowQ {
    int8_t* codes;    // [n_q][n_head * 256]
    float* scales;    // [n_q]
    int* count;       // [tiles]: the tile's CTAs that finished (zero at launch)
    float* pamax;     // [n_q][n_kv_heads]: each part's amax
};
// After the CTA stored its rows' FP16 values and each part's amax: true on the tile's last CTA (all threads call it).
__device__ __forceinline__ bool rowq_last(const RowQ& rq, int key, int n_kv_heads) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(rq.count + key, 1) == n_kv_heads - 1;
    __syncthreads();
    if (last) __threadfence();
    return last;
}
// Row qi's codes and scale from its FP16 values in o16, by `nt` threads (`i` this one's index; the bits of i8::quantize over those values).
__device__ __forceinline__ void rowq_emit(const RowQ& rq, const uint16_t* o16, int qi, int n_kv_heads, int i, int nt) {
    const int K = n_kv_heads * UHEADS * 256;
    float amax = 0.0f;
    for (int h = 0; h < n_kv_heads; ++h) amax = fmaxf(amax, __ldcg(rq.pamax + (size_t) qi * n_kv_heads + h));
    const float inv = basalt::prefill::i8::row_inv(amax);
    const uint16_t* row = o16 + (size_t) qi * K;
    int8_t* dst = rq.codes + (size_t) qi * K;
    for (int c = i * 8; c < K; c += nt * 8) {
        const uint4 u = __ldcg(reinterpret_cast<const uint4*>(row + c));
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        const float2 e = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
        basalt::prefill::i8::codes4(dst + c, a.x, a.y, b.x, b.y, inv);
        basalt::prefill::i8::codes4(dst + c + 4, e.x, e.y, f.x, f.y, inv);
    }
    if (i == 0) rq.scales[qi] = basalt::prefill::i8::row_scale(amax);
}

__device__ __forceinline__ int swz(int row, int col) { return col ^ ((row & 7) << 3); }   // halves
__device__ __forceinline__ unsigned saddr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void ldsm_x2(unsigned& a, unsigned& b, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned* r, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// a barrier of a query's two warps alone (barrier 0 is __syncthreads)
__device__ __forceinline__ void pair_sync(int q) {
    switch (q) {
        case 0: asm volatile("bar.sync 1, 64;\n" ::: "memory"); break;
        case 1: asm volatile("bar.sync 2, 64;\n" ::: "memory"); break;
        case 2: asm volatile("bar.sync 3, 64;\n" ::: "memory"); break;
        case 3: asm volatile("bar.sync 4, 64;\n" ::: "memory"); break;
        case 4: asm volatile("bar.sync 5, 64;\n" ::: "memory"); break;
        case 5: asm volatile("bar.sync 6, 64;\n" ::: "memory"); break;
        case 6: asm volatile("bar.sync 7, 64;\n" ::: "memory"); break;
        default: asm volatile("bar.sync 8, 64;\n" ::: "memory"); break;
    }
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&h);
}

// ---- the union of a tile's selections: ascending blocks, a byte of membership per cell (Basalt's union_kernel, unchanged but the cap) ----
// FLE: PERM: the tile's queries are perm[slot] (-1: none) instead of eight neighbours
template <bool PERM = false>
__global__ void __launch_bounds__(256) union_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int n_q, int cap, int limit,
                                                    UnionTile* __restrict__ tiles, const int* __restrict__ perm) {
    __shared__ unsigned bits[UWORDS];
    __shared__ int pre[UWORDS];
    __shared__ int wsum[8], wmax[8];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    int q = blockIdx.x * UQ + w;
    if constexpr (PERM) {
        q = __ldg(perm + q);
        if (q < 0) q = n_q;
    }
    const int n = q < n_q ? __ldg(steps + (size_t) q * kStepCount + kStepWidth) : 0;
    const int32_t* my = ids + (size_t) q * cap;
    UnionTile& tile = tiles[blockIdx.x];
    int hi = n > 0 ? __ldg(my + n - 1) >> 2 : -1;
    if (lane == 0) wmax[w] = hi;
    __syncthreads();
    hi = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) hi = max(hi, wmax[i]);
    int base = 0;
    for (int b0 = 0; b0 <= hi; b0 += UWIN) {
        const int nw = min(UWORDS, ((hi - b0) >> 5) + 1);
        for (int i = t; i < nw; i += 256) bits[i] = 0u;
        __syncthreads();
        for (int i = lane; i < n; i += 32) {
            const int b = (__ldg(my + i) >> 2) - b0;
            if (b >= 0 && b < UWIN) atomicOr(&bits[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        int c[4], s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            c[j] = i < nw ? __popc(bits[i]) : 0;
            s += c[j];
        }
        int inc = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        if (lane == 31) wsum[w] = inc;
        __syncthreads();
        int wb = 0, total = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wb += i < w ? wsum[i] : 0;
            total += wsum[i];
        }
        if (base + total > limit) {
            if (t == 0) {
                tile.count = UFALLBACK;
                tile.live = 0u;
            }
            return;
        }
        int run = base + wb + inc - s;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            if (i < nw) {
                pre[i] = run;
                unsigned m = bits[i];
                int r = run;
                while (m) {
                    const int bit = __ffs(m) - 1;
                    m &= m - 1;
                    if (r < UCAP) tile.blocks[r] = UnionBlock{b0 + i * 32 + bit, 0u};
                    ++r;
                }
            }
            run += c[j];
        }
        __syncthreads();
        for (int i = lane; i < n; i += 32) {
            const int cell = __ldg(my + i), b = (cell >> 2) - b0;
            if (b >= 0 && b < UWIN) {
                const int r = pre[b >> 5] + __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
                if (r < UCAP) atomicOr(&tile.blocks[r].membership, 1u << (8 * (cell & 3) + w));
            }
        }
        base += total;
        __syncthreads();
    }
    const unsigned lv = __ballot_sync(0xffffffffu, n > 0);
    if (lane == 0) wsum[w] = lv != 0u;
    __syncthreads();
    if (t == 0) {
        unsigned m = 0;
        for (int i = 0; i < 8; ++i) m |= (unsigned) wsum[i] << i;
        tile.count = min(base, UCAP);
        tile.live = m;
    }
}

// ---- the attention over a tile's union: one CTA per (tile, KV head), a warp per query; K / V from FLE's q8_0 rows ----
constexpr int FQ8_HEAD = 272;          // bytes of one KV head in a cell row (8 x 34)
constexpr int FQ8_PIECES = FQ8_HEAD / 16;
// FLE: q8_0 blocks to FP16 (d * q in fp32, rounded once), 8 values a thread and pass; NT: the block's threads
template <int N, int NT>
__device__ __forceinline__ void expand_values(const uint8_t* from, uint16_t* dec, int t) {
    for (int i = t; i < N * 32; i += NT) {
        const int row = i / 32, d = (i % 32) * 8;
        const uint8_t* blk = from + row * FQ8_HEAD + (d >> 5) * 34;
        float sc = __half2float(*reinterpret_cast<const __half*>(blk));
        if (!isfinite(sc)) sc = 0.0f;
        const uint8_t* qs = blk + 2 + (d & 31);
        unsigned out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = pack_h2(sc * (float) (int8_t) qs[2 * j], sc * (float) (int8_t) qs[2 * j + 1]);
        *reinterpret_cast<uint4*>(dec + row * 256 + swz(row, d)) = make_uint4(out[0], out[1], out[2], out[3]);
    }
}
// The same bits as FP16 pairs (Basalt's expand in qsa_prompt_union_tile.cuh), a whole block of 32 values a thread and pass: 0x64xx is 1024 + xx, so a code c + 128 in the
// low byte less 1152 is c exactly, and d * c needs 19 bits at most: one rounding here as there.  A block lies at 34 b: its scale is the lower (b even) or the upper half
// of the word at 34 b rounded down to 4, its codes follow half a word or a word later.
template <int N, int NT>
__device__ __forceinline__ void expand_blocks(const uint8_t* from, uint16_t* dec, int t) {
    for (int i = t; i < N * 8; i += NT) {
        const int row = i / 8, b = i % 8, odd = b & 1;
        const unsigned* w = reinterpret_cast<const unsigned*>(from + row * FQ8_HEAD + (b * 34 & ~3));
        unsigned word = w[0], sc = odd ? word >> 16 : word & 0xffffu;
        if ((sc & 0x7c00u) == 0x7c00u) sc = 0u;   // Inf or NaN reads as zero
        sc |= sc << 16;
        const __half2 d2 = *reinterpret_cast<const __half2*>(&sc);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            unsigned out[4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned next = w[2 * m + j + 1];
                const unsigned codes = __funnelshift_rc(word, next, odd ? 32 : 16) ^ 0x80808080u;
                word = next;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const unsigned up = __byte_perm(codes, 0x64646464u, k ? 0x4342 : 0x4140), bias = 0x64806480u;
                    const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&up), *reinterpret_cast<const __half2*>(&bias)), d2);
                    out[2 * j + k] = *reinterpret_cast<const unsigned*>(&v);
                }
            }
            *reinterpret_cast<uint4*>(dec + row * 256 + swz(row, b * 32 + m * 8)) = make_uint4(out[0], out[1], out[2], out[3]);
        }
    }
}
// Which of a stage's NG groups of 16 keys (four blocks of the union each) hold a cell of query q: bit g.  each false: all as soon as one does.  Uniform in a warp.
template <int NG>
__device__ __forceinline__ unsigned groups_of(const unsigned* mask, int lane, int q, bool each) {
    const unsigned b = __ballot_sync(0xffffffffu, lane < NG * 4 && (mask[min(lane, NG * 4 - 1)] & (0x01010101u << q)) != 0u);
    if (!each) return b ? (1u << NG) - 1u : 0u;
    unsigned a = 0u;
#pragma unroll
    for (int g = 0; g < NG; ++g) a |= ((b >> (4 * g)) & 15u) ? 1u << g : 0u;
    return a;
}
struct UnionSmemF {
    static constexpr int N = 64;   // keys a stage
    union {
        struct {
            alignas(16) uint16_t dec[N * 256];             // the decoded FP16 tile (K, then V)
            alignas(16) uint8_t packed[N * FQ8_HEAD];      // the next q8_0 rows
        } c;
        alignas(16) uint16_t queries[8 * UHEADS * 256];
    };
    int rows[N];
    unsigned mask[N / 4];
};

// MODE 0: q FP32, the ungated FP32 rows into `attn`.  FLE: 1 / 2: q FP16, V's rotation (vrot) and the gate (the second halves of q_full's heads, 1 FP32, 2 BF16) in the
// epilogue, FP16 rows into `out16`.  PACK16: expand_blocks; GROUPS: a query computes only the groups of 16 keys that hold one of its cells (neither changes a bit)
template <int MODE, bool PACK16 = false, bool GROUPS = false>
__global__ void __launch_bounds__(256, 1)
    union_attn_fq8_kernel(const void* __restrict__ q, const uint8_t* __restrict__ kbase, const uint8_t* __restrict__ vbase, long long row_bytes,
                          const UnionTile* __restrict__ tiles, int n_q, int n_kv_heads, float* __restrict__ attn, const void* __restrict__ q_full, uint16_t* out16,
                          int vrot, RowQ rq) {
    using S = UnionSmemF;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int qi = group * UQ + warp;
    const bool live = qi < n_q && ((tile.live >> warp) & 1u);
    const int n_head = n_kv_heads * UHEADS;
    const int end = count * 4;

    for (int i = t; i < UQ * UHEADS * 32; i += 256) {
        const int row = i / 32, d = (i % 32) * 8, qq = group * UQ + row / UHEADS, h = row % UHEADS;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (qq < n_q) {
            const size_t at = ((size_t) qq * n_head + head * UHEADS + h) * 256 + d;
            if constexpr (MODE == 0) {
                const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + at);
                const float4 x = __ldg(src), y = __ldg(src + 1);
                v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
            } else {
                v = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at));
            }
        }
        *reinterpret_cast<uint4*>(s.queries + row * 256 + swz(row, d)) = v;
    }
    __syncthreads();
    unsigned qf[16][2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int r = warp * 8 + (lane & 7), d = k * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * 256 + swz(r, d)));
    }
    __syncthreads();

    struct Rows {
        unsigned m;
        int row[4];
    };
    auto fetch = [&](int start) {
        Rows f{0u, {-1, -1, -1, -1}};
        if (t < N / 4) {
            const int e = start / 4 + t;
            int id = -1;
            if (e < count) {
                const UnionBlock b = tile.blocks[e];
                id = b.id;
                f.m = b.membership;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (id >= 0 && ((f.m >> (8 * r)) & 0xffu)) f.row[r] = id * 4 + r;   // FLE: cell = position
        }
        return f;
    };
    auto publish = [&](const Rows& f) {
        if (t < N / 4) {
            s.mask[t] = f.m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.row[r];
        }
        __syncthreads();
    };
    // FLE: the head's 272 bytes of each row (17 pieces) into the packed slot
    auto stage = [&](bool key) {
        const uint8_t* base = (key ? kbase : vbase) + (size_t) head * FQ8_HEAD;
        for (int i = t; i < N * FQ8_PIECES; i += 256) {
            const int row = i / FQ8_PIECES, c = i % FQ8_PIECES;
            const long long r = s.rows[row];
            uint8_t* dst = s.c.packed + row * FQ8_HEAD + c * 16;
            if (r >= 0) cp16(dst, base + r * row_bytes + c * 16);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
    };
    // FLE: q8_0 blocks to FP16 (d * q in fp32, rounded once), 8 values a thread
    auto expand = [&]() {
        if constexpr (PACK16) {
            expand_blocks<N, 256>(s.c.packed, s.c.dec, t);
        } else {
        for (int i = t; i < N * 32; i += 256) {
            const int row = i / 32, d = (i % 32) * 8;
            const uint8_t* blk = s.c.packed + row * FQ8_HEAD + (d >> 5) * 34;
            float sc = __half2float(*reinterpret_cast<const __half*>(blk));
            if (!isfinite(sc)) sc = 0.0f;
            const uint8_t* qs = blk + 2 + (d & 31);
            unsigned out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) out[j] = pack_h2(sc * (float) (int8_t) qs[2 * j], sc * (float) (int8_t) qs[2 * j + 1]);
            *reinterpret_cast<uint4*>(s.c.dec + row * 256 + swz(row, d)) = make_uint4(out[0], out[1], out[2], out[3]);
        }
        }
        __syncthreads();
    };

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)

    Rows ahead{};
    if (end > 0) {
        publish(fetch(0));
        stage(true);
        cp_commit();
        ahead = fetch(N);
    }
    for (int start = 0; start < end; start += N) {
        cp_wait0();
        __syncthreads();
        expand();   // K decoded
        stage(false);
        cp_commit();
        unsigned grp = 0u;
        bool mine;
        if constexpr (GROUPS) {
            grp = groups_of<N / 16>(s.mask, lane, warp, true);
            mine = grp != 0u;
        } else {
            mine = __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x01010101u << warp)));
        }
        float score[N / 16][4];
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = -INFINITY;
            if (!mine) continue;
            if constexpr (GROUPS)
                if (!((grp >> n) & 1u)) continue;
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                unsigned kf[4];
                const int r = n * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int d = k * 16 + (lane >> 4) * 8;
                ldsm_x4(kf, saddr(s.c.dec + r * 256 + swz(r, d)));
                mma(score[n], kf, qf[k][0], qf[k][1]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = n * 16 + gid + (j / 2) * 8;
                if (!(s.mask[r / 4] & (1u << (8 * (r % 4) + warp)))) score[n][j] = -INFINITY;
            }
        }
        cp_wait0();
        __syncthreads();
        expand();   // V decoded
        const uint16_t* vs = s.c.dec;
        if (start + N < end) {
            publish(ahead);
            stage(true);
            cp_commit();
            ahead = fetch(start + 2 * N);
        }
        if (!mine) continue;
        float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < N / 16; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) m[j % 2] = fmaxf(m[j % 2], score[n][j]);
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = mx[h] == -INFINITY ? 0.0f : mx[h] * scale;
            alpha[h] = ex2(__fmaf_rn(prev, scale, -smx[h]));
        }
        unsigned pf[N / 16][2];
        float ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2(__fmaf_rn(score[n][j], scale, -smx[j % 2]));
                ts[j % 2] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + gid / 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[n][j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
#pragma unroll
            for (int k = 0; k < N / 16; ++k) {
                if constexpr (GROUPS)
                    if (!((grp >> k) & 1u)) continue;
                unsigned vf[4];
                const int r = k * 16 + (lane & 7) + (lane >> 4) * 8;
                const int d = n * 16 + ((lane >> 3) & 1) * 8;
                ldsm_x4_t(vf, saddr(vs + r * 256 + swz(r, d)));
                mma(acc[n], vf, pf[k][0], pf[k][1]);
            }
        }
    }
    cp_wait0();
    if (live) {
        float inv[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = sum[h];
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
            inv[h] = l > 0.0f ? 1.0f / l : 0.0f;
        }
        if constexpr (MODE != 0) {
            // FLE: vrot_gate_kernel's arithmetic in its order.  acc[n][j] is value d = n * 16 + (j >> 1) * 8 + gid of head lid * 2 + (j & 1): d's bits 0..2 lie across the
            // lanes, 3..5 in the registers
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[n][j] *= inv[j % 2];
            if (vrot) {
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[n][j] *= 1.0f / 8.0f;
#pragma unroll
                for (int bit = 1; bit < 8; bit <<= 1)
#pragma unroll
                    for (int n = 0; n < 16; ++n)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float peer = __shfl_xor_sync(0xffffffffu, acc[n][j], bit << 2);
                            acc[n][j] = (gid & bit) ? __fsub_rn(peer, acc[n][j]) : __fadd_rn(acc[n][j], peer);
                        }
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float a = acc[n][j], b = acc[n][j + 2];
                        acc[n][j] = __fadd_rn(a, b);
                        acc[n][j + 2] = __fsub_rn(a, b);
                    }
#pragma unroll
                for (int step = 1; step < 4; step <<= 1)
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        if (n & step) continue;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float a = acc[n][j], b = acc[n + step][j];
                            acc[n][j] = __fadd_rn(a, b);
                            acc[n + step][j] = __fsub_rn(a, b);
                        }
                    }
            }
            // an 8 x 8 exchange over the lanes' gid: slot m of group k then holds value (8 k + gid) * 8 + m, eight consecutive values a lane (16-byte accesses)
            const auto slot = [&](int hh, int k, int m) -> float& { return acc[k * 4 + (m >> 1)][((m & 1) << 1) | hh]; };
#pragma unroll
            for (int bit = 4; bit > 0; bit >>= 1) {
                const bool up = (gid & bit) != 0;
#pragma unroll
                for (int k = 0; k < 4; ++k)
#pragma unroll
                    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            if (m & bit) continue;
                            float &lo = slot(hh, k, m), &hi = slot(hh, k, m | bit);
                            const float got = __shfl_xor_sync(0xffffffffu, up ? lo : hi, bit << 2);
                            if (up) lo = got;
                            else hi = got;
                        }
            }
            float amax = 0.0f;   // of this part's FP16 values (rq)
#pragma unroll
            for (int k = 0; k < 4; ++k)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const size_t row = (size_t) qi * n_head + head * UHEADS + lid * 2 + hh;
                    const int d0 = (8 * k + gid) * 8;
                    float raw[8];
                    if constexpr (MODE == 1) {
                        const float4* g = reinterpret_cast<const float4*>(static_cast<const float*>(q_full) + row * 512 + 256 + d0);
                        const float4 a = __ldg(g), b = __ldg(g + 1);
                        raw[0] = a.x; raw[1] = a.y; raw[2] = a.z; raw[3] = a.w; raw[4] = b.x; raw[5] = b.y; raw[6] = b.z; raw[7] = b.w;
                    } else {
                        const uint4 w = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q_full) + row * 512 + 256 + d0));
                        const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            raw[2 * i] = __uint_as_float(u[i] << 16);
                            raw[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
                        }
                    }
                    unsigned o[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) o[i] = pack_h2(gate_fast(slot(hh, k, 2 * i), raw[2 * i]), gate_fast(slot(hh, k, 2 * i + 1), raw[2 * i + 1]));
                    *reinterpret_cast<uint4*>(out16 + row * 256 + d0) = make_uint4(o[0], o[1], o[2], o[3]);
                    if (rq.codes != nullptr)
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&o[i]));
                            amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
                        }
                }
            if (rq.codes != nullptr) {
                amax = basalt::prefill::i8::warp_amax(amax);
                if (lane == 0) rq.pamax[(size_t) qi * n_kv_heads + head] = amax;
            }
        } else {
#pragma unroll
            for (int n = 0; n < 16; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float x = acc[n][j] * inv[j % 2];
                    const float y = __shfl_xor_sync(0xffffffffu, x, 4);
                    if (!(gid & 1)) {
                        const int h = head * UHEADS + lid * 2 + j % 2, d = n * 16 + gid + (j / 2) * 8;
                        const size_t at = ((size_t) qi * n_head + h) * 256 + d;
                        *reinterpret_cast<float2*>(attn + at) = make_float2(x, y);
                    }
                }
            }
        }
    }
    if constexpr (MODE != 0) {
        if (rq.codes != nullptr && rowq_last(rq, group, n_kv_heads) && live) rowq_emit(rq, out16, qi, n_kv_heads, lane, 32);
    }
}
// ===== END Apache-2.0 section =====

#include "fle_prompt_attn_pair.cuh"

// FLE (MIT): the attention rows' V rotation undone (FLE's attn_rot: H64 / 8 in each block of 64, its own inverse; the decode path's butterflies), the
// sigmoid gate of q_full's second halves (gate_fast, the decode path's), FP16 rows for the o-projection.  Block (query, head), 256 threads.
__global__ void __launch_bounds__(256) vrot_gate_kernel(const float* __restrict__ attn, const float* __restrict__ q_full, uint16_t* __restrict__ out, int n_head,
                                                        int vrot) {
    __shared__ float s_rot[256];
    const int qi = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    float o = attn[((size_t) qi * n_head + h) * 256 + d];
    if (vrot) {
        o *= 1.0f / 8.0f;
#pragma unroll
        for (int bit = 1; bit < 32; bit <<= 1) {
            const float peer = __shfl_xor_sync(0xffffffffu, o, bit);
            o = (d & bit) ? __fsub_rn(peer, o) : __fadd_rn(o, peer);
        }
        s_rot[d] = o;
        __syncthreads();
        const float peer = s_rot[d ^ 32];
        o = (d & 32) ? __fsub_rn(peer, o) : __fadd_rn(o, peer);
    }
    const float raw = q_full[((size_t) qi * n_head + h) * 512 + 256 + d];
    out[((size_t) qi * n_head + h) * 256 + d] = __half_as_ushort(__float2half_rn(gate_fast(o, raw)));
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// The levers of FLE 2.2, 0: the kernel before it; they act on the kernels with the gate inside (FLE_BASALT_PROMPT_GATE on).  pair, pack16, group and own leave
// every bit as it was, order changes the order of summation.
struct Wahl {
    bool pair, pack16, group, own;
    int order;     // 0: by position, 1: by the set of queries that use a block, 2: and the groups dealt out to the stages
    bool bundle;   // similar queries into one tile (pair only); its gain hangs on the text: off until measured
    int keys;      // 64 or 96: a stage of the pair kernel (FLE_BASALT_PROMPT_ATTN_STUFE; 96 comes with pack16 and without own: two planes would not fit)
};
bool env_on(const char* name, bool def = true) {
    const char* v = std::getenv(name);
    return v == nullptr ? def : std::atoi(v) != 0;
}
Wahl& wahl() {
    static Wahl w{env_on("FLE_BASALT_PROMPT_ATTN_PAAR"), env_on("FLE_BASALT_PROMPT_ATTN_PACK16"), env_on("FLE_BASALT_PROMPT_ATTN_GRUPPE"), env_on("FLE_BASALT_PROMPT_ATTN_EIGEN"),
                  std::getenv("FLE_BASALT_PROMPT_ATTN_ORDNUNG") != nullptr ? std::atoi(std::getenv("FLE_BASALT_PROMPT_ATTN_ORDNUNG")) : 2, env_on("FLE_BASALT_PROMPT_ATTN_BUENDEL", false),
                  std::getenv("FLE_BASALT_PROMPT_ATTN_STUFE") != nullptr && std::atoi(std::getenv("FLE_BASALT_PROMPT_ATTN_STUFE")) == 96 ? 96 : 64};
    return w;
}

template <int MODE, bool PACK16 = false, bool GROUPS = false>
void launch_attn(const void* q, const void* k_cells, const void* v_cells, long long row_bytes, const UnionTile* tiles, int64_t n_q, int n_kv_heads, float* attn,
                 const void* q_full, uint16_t* out16, bool vrot, const RowQ& rq, cudaStream_t st) {
    static bool attr = false;
    if (!attr) {
        ck(cudaFuncSetAttribute(union_attn_fq8_kernel<MODE, PACK16, GROUPS>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(UnionSmemF)), "union attention smem");
        attr = true;
    }
    const unsigned groups = (unsigned) ((n_q + UQ - 1) / UQ);
    union_attn_fq8_kernel<MODE, PACK16, GROUPS><<<dim3(groups, (unsigned) n_kv_heads), 256, sizeof(UnionSmemF), st>>>(
        q, (const uint8_t*) k_cells, (const uint8_t*) v_cells, row_bytes, tiles, (int) n_q, n_kv_heads, attn, q_full, out16, vrot ? 1 : 0, rq);
    ck(cudaGetLastError(), "union_attn_fq8_kernel");
}
template <int MODE, bool PACK16, int KEYS, bool OWN>
void launch_pair(const void* q, const void* k_cells, const void* v_cells, long long row_bytes, const UnionTile* tiles, int64_t n_q, int n_kv_heads, const void* q_full,
                 uint16_t* out16, bool vrot, bool each, const RowQ& rq, const int* perm, cudaStream_t st) {
    static bool attr = false;
    if (!attr) {
        ck(cudaFuncSetAttribute(union_attn_fq8_pair_kernel<MODE, PACK16, KEYS, OWN>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(UnionSmemP<KEYS, OWN>)), "union attention pair smem");
        attr = true;
    }
    const unsigned groups = (unsigned) ((n_q + UQ - 1) / UQ);
    union_attn_fq8_pair_kernel<MODE, PACK16, KEYS, OWN><<<dim3(groups, (unsigned) n_kv_heads), 512, sizeof(UnionSmemP<KEYS, OWN>), st>>>(
        static_cast<const uint16_t*>(q), (const uint8_t*) k_cells, (const uint8_t*) v_cells, row_bytes, tiles, (int) n_q, n_kv_heads, q_full, out16, vrot ? 1 : 0,
        each ? 1 : 0, rq, perm);
    ck(cudaGetLastError(), "union_attn_fq8_pair_kernel");
}
template <int MODE>
void launch_gated(const Wahl& w, const void* q, const void* k_cells, const void* v_cells, long long row_bytes, const UnionTile* tiles, int64_t n_q, int n_kv_heads,
                  const void* q_full, uint16_t* out16, bool vrot, const RowQ& rq, const int* perm, cudaStream_t st) {
    if (w.pair) {
        if (w.pack16 && w.keys == 96) launch_pair<MODE, true, 96, false>(q, k_cells, v_cells, row_bytes, tiles, n_q, n_kv_heads, q_full, out16, vrot, w.group, rq, perm, st);
        else if (w.pack16 && w.own) launch_pair<MODE, true, 64, true>(q, k_cells, v_cells, row_bytes, tiles, n_q, n_kv_heads, q_full, out16, vrot, w.group, rq, perm, st);
        else if (w.pack16) launch_pair<MODE, true, 64, false>(q, k_cells, v_cells, row_bytes, tiles, n_q, n_kv_heads, q_full, out16, vrot, w.group, rq, perm, st);
        else launch_pair<MODE, false, 64, false>(q, k_cells, v_cells, row_bytes, tiles, n_q, n_kv_heads, q_full, out16, vrot, w.group, rq, perm, st);
    } else if (w.pack16) {
        if (w.group) launch_attn<MODE, true, true>(q, k_cells, v_cells, row_bytes, tiles, n_q, n_kv_heads, nullptr, q_full, out16, vrot, rq, st);
        else launch_attn<MODE, true, false>(q, k_cells, v_cells, row_bytes, tiles, n_q, n_kv_heads, nullptr, q_full, out16, vrot, rq, st);
    } else {
        if (w.group) launch_attn<MODE, false, true>(q, k_cells, v_cells, row_bytes, tiles, n_q, n_kv_heads, nullptr, q_full, out16, vrot, rq, st);
        else launch_attn<MODE, false, false>(q, k_cells, v_cells, row_bytes, tiles, n_q, n_kv_heads, nullptr, q_full, out16, vrot, rq, st);
    }
}

// FLE_BASALT_PROMPT_ATTN_ZAEHL=1 (a measuring aid, it waits for the card): what the tiles' unions of this call cost.  A query group is one query times 16 keys, 32 MMAs of
// 16 x 8 x 16 a KV head.  "needed": the cells the queries selected, without any waste.  The last column: the union with
// FLE_BASALT_PROMPT_ATTN_BUENDEL=1 (without it; with it, the tiles are the bundled ones).
void count_unions(const UnionTile* tiles, int64_t n_q, cudaStream_t st) {
    const int groups = (int) ((n_q + UQ - 1) / UQ);
    std::vector<UnionTile> h((size_t) groups);
    ck(cudaMemcpyAsync(h.data(), tiles, h.size() * sizeof(UnionTile), cudaMemcpyDeviceToHost, st), "union counts");
    ck(cudaStreamSynchronize(st), "union counts");
    // [0]: by position, [1]: in Gray order, [2]: dealt out to the stages.  part: the groups GRUPPE computes.  clocks: tensor-core clocks of the fullest sub-partition, stage by
    // stage, with PAAR and GRUPPE: 16 a product (512 FP16 products with FP32 sums a clock and SM: NVIDIA RTX Blackwell PRO white paper, table 4), warps on sub-partitions by
    // their number modulo 4 (assumed)
    double blocks = 0, need = 0, whole[3] = {0, 0, 0}, part[3] = {0, 0, 0}, clocks[3] = {0, 0, 0}, stages = 0;
    int most = 0;
    std::vector<std::vector<int>> sel((size_t) groups * UQ);
    std::vector<unsigned> m, g4, dealt;
    for (int g = 0; g < groups; ++g) {
        const UnionTile& T = h[(size_t) g];
        if (T.count <= 0) continue;
        blocks += T.count;
        most = std::max(most, T.count);
        stages += (T.count + 15) / 16;
        m.assign((size_t) T.count, 0u);
        for (int i = 0; i < T.count; ++i) {
            m[(size_t) i] = query_set(T.blocks[i].membership);
            need += __builtin_popcount(m[(size_t) i]) / 4.0;
            for (int q = 0; q < UQ; ++q)
                if ((m[(size_t) i] >> q) & 1u) sel[(size_t) g * UQ + q].push_back(T.blocks[i].id);
        }
        const auto fours = [&] {
            g4.assign((size_t) (T.count + 3) / 4, 0u);
            for (int i = 0; i < T.count; ++i) g4[(size_t) i / 4] |= m[(size_t) i];
        };
        const auto cost = [&](int k) {
            for (size_t at = 0; at < g4.size(); at += 4) {
                unsigned all = 0u;
                int qk[4] = {0, 0, 0, 0}, pv[2] = {0, 0};
                for (int q = 0; q < UQ; ++q) {
                    int c = 0;
                    for (size_t j = at; j < std::min(at + 4, g4.size()); ++j) c += (g4[j] >> q) & 1u;
                    const int first = (2 * q) % 4 + ((q >> 1) & 1), rest = (2 * q) % 4 + 1 - ((q >> 1) & 1);
                    qk[first] += (c + 1) / 2 * 16;
                    qk[rest] += c / 2 * 16;
                    pv[q % 2] += c * 8;
                    part[k] += c;
                    all |= c ? 1u << q : 0u;
                }
                whole[k] += 4 * __builtin_popcount(all);
                clocks[k] += 16.0 * (std::max(std::max(qk[0], qk[1]), std::max(qk[2], qk[3])) + std::max(pv[0], pv[1]));
            }
        };
        fours();
        cost(0);
        std::stable_sort(m.begin(), m.end(), [](unsigned a, unsigned b) { return gray_rank(a) < gray_rank(b); });
        fours();
        cost(1);
        const int full = T.count / 4;
        if (full > 4) {
            std::stable_sort(g4.begin(), g4.begin() + full, [](unsigned a, unsigned b) { return even_less_odd(a) < even_less_odd(b); });
            dealt = g4;
            for (int r = 0; r < full; ++r) g4[(size_t) dealt_place(r, full)] = dealt[(size_t) r];
        }
        cost(2);
    }
    std::vector<int> order(sel.size());
    std::iota(order.begin(), order.end(), 0);
    std::vector<unsigned> sig(sel.size(), 0u);   // query_sig_kernel's
    for (size_t q = 0; q < sel.size(); ++q)
        for (int f = 0; f < SIGS; ++f) {
            unsigned lo = 0xffffffffu;
            for (const int b : sel[q]) lo = std::min(lo, sig_hash(b, f));
            sig[q] = (sig[q] << 8) | (lo & 0xffu);
        }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return sig[(size_t) a] < sig[(size_t) b]; });
    double hashed = 0;
    std::vector<int> u;
    for (size_t at = 0; at < order.size(); at += UQ) {
        u.clear();
        for (size_t j = at; j < std::min(at + UQ, order.size()); ++j) u.insert(u.end(), sel[(size_t) order[j]].begin(), sel[(size_t) order[j]].end());
        std::sort(u.begin(), u.end());
        hashed += (double) (std::unique(u.begin(), u.end()) - u.begin());
    }
    const double k = 1.0 / groups;
    std::fprintf(stderr,
                 "union attention: %lld rows; a tile: %.0f cells (at most %d) in %.1f stages, bundled by min-hash %.0f cells; query groups needed %.0f; by position %.0f in whole stages, "
                 "%.0f by group, %.0fk clocks; Gray order %.0f, %.0f, %.0fk; dealt out %.0f, %.0f, %.0fk\n",
                 (long long) n_q, 4 * blocks * k, 4 * most, stages * k, 4 * hashed * k, need * k, whole[0] * k, part[0] * k, clocks[0] * k / 1000, whole[1] * k, part[1] * k,
                 clocks[1] * k / 1000, whole[2] * k, part[2] * k, clocks[2] * k / 1000);
}
size_t a256(size_t b) { return (b + 255) & ~(size_t) 255; }
size_t tiles_bytes(int64_t n_q) { return a256((size_t) ((n_q + UQ - 1) / UQ) * sizeof(UnionTile)); }

}  // namespace

constexpr int MAX_BUNDLE = 20480;   // rows of a call that query_rank_kernel's shared memory takes (80 KiB)

// the tiles' unions, then RowQ's counters and part maxima (any count of KV heads up to 2), then the queries' order and signatures
size_t union_scratch_bytes(int64_t n_q) {
    const size_t groups = (size_t) ((n_q + UQ - 1) / UQ);
    return tiles_bytes(n_q) + a256(groups * 4) + a256((size_t) n_q * 2 * 4) + 2 * a256(groups * UQ * 4) + 256;
}

// for the kernel test: the levers as given instead of the environment's; -1 leaves one as it is
void union_attn_wahl(int pair, int pack16, int group, int own, int order, int bundle, int keys) {
    Wahl& w = wahl();
    if (pair >= 0) w.pair = pair != 0;
    if (pack16 >= 0) w.pack16 = pack16 != 0;
    if (group >= 0) w.group = group != 0;
    if (own >= 0) w.own = own != 0;
    if (order >= 0) w.order = order;
    if (bundle >= 0) w.bundle = bundle != 0;
    if (keys >= 0) w.keys = keys == 96 ? 96 : 64;
}

// q [n_q][16][256] (normed, roped, rotated like FLE's K cells), ids / steps of the selection, FLE's q8_0 K / V rows; out16 [n_q][16][256] gated FP16.
// attn: [n_q][16][256] FP32 scratch (the ungated rows): q and q_full are FP32 rows, two kernels.  nullptr: q is FP16, q_full FP32 or (gate_bf16) BF16, one kernel.
// codes / scales (one kernel only; null: none): out16 as int8 rows [n_q][4096] with one scale a row, i8::quantize's bits (a plane of prefill/i8_gemm.hpp).
void union_attn(const void* q, const void* k_cells, const void* v_cells, long long row_bytes, bool vrot, const int32_t* ids, const int32_t* steps, int64_t cap,
                int64_t n_q, int n_kv_heads, const void* q_full, bool gate_bf16, float* attn, uint16_t* out16, void* scratch, cudaStream_t st,
                int8_t* codes, float* scales) {
    if (n_q <= 0) return;
    if (n_kv_heads * UHEADS != 16 || (row_bytes & 15) != 0 || ((uintptr_t) k_cells & 15) != 0 || ((uintptr_t) v_cells & 15) != 0)
        throw std::runtime_error("prompt attention: geometry or alignment the union kernel does not take");
    if (attn != nullptr && gate_bf16) throw std::runtime_error("prompt attention: BF16 gate rows need the gated kernel");
    UnionTile* tiles = static_cast<UnionTile*>(scratch);
    const int groups = (int) ((n_q + UQ - 1) / UQ);
    const Wahl w = wahl();
    if (attn != nullptr || !(w.pair && w.bundle && n_q <= MAX_BUNDLE)) {
        union_kernel<<<groups, 256, 0, st>>>(ids, steps, (int) n_q, (int) cap, UCAP, tiles, nullptr);
        ck(cudaGetLastError(), "union_kernel");
    }
    RowQ rq{};
    if (attn == nullptr) {
        if (codes != nullptr) {
            uint8_t* at = static_cast<uint8_t*>(scratch) + tiles_bytes(n_q);
            rq = RowQ{codes, scales, reinterpret_cast<int*>(at), reinterpret_cast<float*>(at + a256((size_t) groups * 4))};
            ck(cudaMemsetAsync(rq.count, 0, (size_t) groups * 4, st), "union attention counters");
        }
        int* perm = nullptr;
        if (w.pair && w.bundle && n_q <= MAX_BUNDLE) {
            perm = reinterpret_cast<int*>(static_cast<uint8_t*>(scratch) + tiles_bytes(n_q) + a256((size_t) groups * 4) + a256((size_t) n_q * 2 * 4));
            unsigned* sig = reinterpret_cast<unsigned*>(reinterpret_cast<uint8_t*>(perm) + a256((size_t) groups * UQ * 4));
            query_sig_kernel<<<(unsigned) ((n_q + 7) / 8), 256, 0, st>>>(ids, steps, (int) n_q, (int) cap, sig);
            ck(cudaGetLastError(), "query_sig_kernel");
            static bool attr = false;
            if (!attr) {
                ck(cudaFuncSetAttribute(query_rank_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, MAX_BUNDLE * 4), "query_rank_kernel smem");
                attr = true;
            }
            query_rank_kernel<<<(unsigned) ((groups * UQ + 255) / 256), 256, (size_t) ((n_q + 3) & ~3) * 4, st>>>(sig, (int) n_q, groups * UQ, perm);
            ck(cudaGetLastError(), "query_rank_kernel");
            union_kernel<true><<<groups, 256, 0, st>>>(ids, steps, (int) n_q, (int) cap, UCAP, tiles, perm);
            ck(cudaGetLastError(), "union_kernel");
        }
        static const bool zaehl = std::getenv("FLE_BASALT_PROMPT_ATTN_ZAEHL") != nullptr && std::atoi(std::getenv("FLE_BASALT_PROMPT_ATTN_ZAEHL")) != 0;
        if (zaehl) count_unions(tiles, n_q, st);
        if (w.order > 0) {
            union_order_kernel<<<groups, 256, 0, st>>>(tiles, w.order > 1 ? 1 : 0);
            ck(cudaGetLastError(), "union_order_kernel");
        }
        if (gate_bf16) launch_gated<2>(w, q, k_cells, v_cells, row_bytes, tiles, n_q, n_kv_heads, q_full, out16, vrot, rq, perm, st);
        else launch_gated<1>(w, q, k_cells, v_cells, row_bytes, tiles, n_q, n_kv_heads, q_full, out16, vrot, rq, perm, st);
        return;
    }
    if (codes != nullptr) throw std::runtime_error("prompt attention: int8 rows need the gated kernel");
    launch_attn<0>(q, k_cells, v_cells, row_bytes, tiles, n_q, n_kv_heads, attn, nullptr, nullptr, false, rq, st);
    vrot_gate_kernel<<<dim3((unsigned) n_q, (unsigned) (n_kv_heads * UHEADS)), 256, 0, st>>>(attn, static_cast<const float*>(q_full), out16, n_kv_heads * UHEADS, vrot ? 1 : 0);
    ck(cudaGetLastError(), "vrot_gate_kernel");
}

}  // namespace fle_basalt_pattn
