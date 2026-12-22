// fle_prompt_attn.cu - prefill in FLE, stage 3: the QSA prompt attention of a prompt chunk over FLE's q8_0 cells, as a query-tile block union.
//
// Adapted from Basalt src/models/qwen4exp/kernels/qsa_prompt_union.cu, qsa_prompt_union_tile.cuh and qsa_prompt_union_common.cuh @ cad2bacd (v0.10.0),
// which Basalt adapted from NInfer (src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/block_union.cu, tile.cuh, cache.cuh, compact.cuh); Apache License,
// Version 2.0 (licenses/LICENSE-Apache-2.0, NOTICE-basalt.md "Stage 3"), taken by decision Nr. 1977.  FLE's changes, all inside the marked section:
//   - the keys and values come from FLE's q8_0 cache rows (cell = position, `row_bytes` a cell, KV head h at h * 272 bytes: 8 ggml block_q8_0 of 34 bytes,
//     an fp16 scale per 32 values) instead of Basalt's paged int8 / fp16 pools: staged as 17 16-byte pieces a row, decoded to FP16 (d * q in fp32, rounded once);
//   - the union holds every block eight queries can select (no split-D fallback); the output is the ungated FP32 rows (FLE rotates V back and gates after);
//   - prefill_union_vrot_gate (FLE, MIT): FLE's V rotation undone (H64 / 8 in each block of 64, the decode path's butterflies), then the gate and FP16.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

namespace fle_basalt_pattn {
namespace {

using basalt::kernels::kStepCount;
using basalt::kernels::kStepWidth;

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
__global__ void __launch_bounds__(256) union_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int n_q, int cap, int limit,
                                                    UnionTile* __restrict__ tiles) {
    __shared__ unsigned bits[UWORDS];
    __shared__ int pre[UWORDS];
    __shared__ int wsum[8], wmax[8];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int q = blockIdx.x * UQ + w;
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

__global__ void __launch_bounds__(256, 1)
    union_attn_fq8_kernel(const float* __restrict__ q, const uint8_t* __restrict__ kbase, const uint8_t* __restrict__ vbase, long long row_bytes,
                          const UnionTile* __restrict__ tiles, int n_q, int n_kv_heads, float* __restrict__ attn) {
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
            const float4* src = reinterpret_cast<const float4*>(q + at);
            const float4 x = __ldg(src), y = __ldg(src + 1);
            v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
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
        const bool mine = __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x01010101u << warp)));
        float score[N / 16][4];
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = -INFINITY;
            if (!mine) continue;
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
// ===== END Apache-2.0 section =====

// FLE (MIT): the attention rows' V rotation undone (FLE's attn_rot: H64 / 8 in each block of 64, its own inverse; the decode path's butterflies), the
// sigmoid gate of q_full's second halves (gate_fast, the decode path's), FP16 rows for the o-projection.  Block (query, head), 256 threads.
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

}  // namespace

size_t union_scratch_bytes(int64_t n_q) { return (size_t) ((n_q + UQ - 1) / UQ) * sizeof(UnionTile) + 256; }

// q [n_q][16][256] FP32 (normed, roped, rotated like FLE's K cells), ids / steps of the selection, FLE's q8_0 K / V rows; out16 [n_q][16][256] gated FP16.
// attn: [n_q][16][256] FP32 scratch (the ungated rows).
void union_attn(const float* q, const void* k_cells, const void* v_cells, long long row_bytes, bool vrot, const int32_t* ids, const int32_t* steps, int64_t cap,
                int64_t n_q, int n_kv_heads, const float* q_full, float* attn, uint16_t* out16, void* scratch, cudaStream_t st) {
    if (n_q <= 0) return;
    if (n_kv_heads * UHEADS != 16 || (row_bytes & 15) != 0 || ((uintptr_t) k_cells & 15) != 0 || ((uintptr_t) v_cells & 15) != 0)
        throw std::runtime_error("prompt attention: geometry or alignment the union kernel does not take");
    static bool attr = false;
    if (!attr) {
        ck(cudaFuncSetAttribute(union_attn_fq8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(UnionSmemF)), "union attention smem");
        attr = true;
    }
    UnionTile* tiles = static_cast<UnionTile*>(scratch);
    const int groups = (int) ((n_q + UQ - 1) / UQ);
    union_kernel<<<groups, 256, 0, st>>>(ids, steps, (int) n_q, (int) cap, UCAP, tiles);
    ck(cudaGetLastError(), "union_kernel");
    union_attn_fq8_kernel<<<dim3((unsigned) groups, (unsigned) n_kv_heads), 256, sizeof(UnionSmemF), st>>>(q, (const uint8_t*) k_cells, (const uint8_t*) v_cells,
                                                                                                         row_bytes, tiles, (int) n_q, n_kv_heads, attn);
    ck(cudaGetLastError(), "union_attn_fq8_kernel");
    vrot_gate_kernel<<<dim3((unsigned) n_q, (unsigned) (n_kv_heads * UHEADS)), 256, 0, st>>>(attn, q_full, out16, n_kv_heads * UHEADS, vrot ? 1 : 0);
    ck(cudaGetLastError(), "vrot_gate_kernel");
}

}  // namespace fle_basalt_pattn
