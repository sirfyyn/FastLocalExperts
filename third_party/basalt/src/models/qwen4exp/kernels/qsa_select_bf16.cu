// Adapted from Basalt src/models/qwen4exp/kernels/qsa_select_scores.cuh and qsa_select_entry.cuh @ 1df58a0a (main of 25 December 2026, with pull request #3688,
// commit 5d2815401); the BF16 scorer is adapted from NInfer, Apache License, Version 2.0 (licenses/LICENSE-Apache-2.0, third_party/basalt/THIRD_PARTY_LICENSES),
// the rest MIT (Copyright (c) 2026 Jesús Gulfo).
// FLE changes: a translation unit of its own (qsa_select.cu, which the decode windows load, stays as it is), so the tail block's kernel is here a second time.
// src/models/qwen4exp/kernels/qsa_select_bf16.cu - the prompt path's block scores in BF16 MMA, see include/basalt/models/qwen4exp/kernels/qsa_select.hpp
// (qsa_block_scores_bf16).
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;

// the tail block n_bid of each query: exactly block_scores_kernel's arithmetic for that block
__global__ void __launch_bounds__(32) bf16_scores_tail_kernel(const float* __restrict__ dead,
                                                               const float* __restrict__ q_idx,
                                                               const int32_t* __restrict__ steps,
                                                               int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    if (n_bid >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + n_bid] = score;
    }
}

// ===== BEGIN Apache-2.0 section (NInfer indexer scorer via Basalt qsa_select_scores.cuh) =====
// ---- the block scores in BF16 MMA, adapted from NInfer (Apache-2.0, see THIRD_PARTY_LICENSES),
// src/ops/softmax_attention/qsa/indexer/score.cuh (indexer_score_tile): a CTA holds a tile of 32 queries' indexer
// heads as A fragments (rows (query, head), BF16) and walks a stripe of 32-block key stages (BF16 in shared memory,
// double-buffered through registers); relu per head, the heads summed by two shuffles. Blocks < n_bid only; the tail
// block is bf16_scores_tail_kernel's.
constexpr int BF_QT = 32;                    // queries per CTA (8 warps x 4 queries x 4 heads)
constexpr int BF_NB = 32;                    // blocks per key stage
static_assert(BF_NB == 32, "one 8-key fragment per indexer head after the exchange");
constexpr int BF_KS = IDX_DIM + 8;           // key row stride in BF16 values (conflict-free fragment reads)
constexpr int BF_SMEM = 2 * BF_NB * BF_KS * (int) sizeof(uint16_t);

__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(256, 2) block_scores_bf16_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                const float* __restrict__ q_idx,
                                                                const int32_t* __restrict__ steps, int64_t nq,
                                                                int64_t max_blocks, int64_t reach,
                                                                float* __restrict__ out) {
    extern __shared__ __align__(16) float bsm[];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * BF_QT;
    // the key range: blocks below the tile's largest n_bid (each query writes below its own)
    __shared__ int s_hi;
    if (t == 0) s_hi = 0;
    __syncthreads();
    if (t < BF_QT && q0 + t < nq) atomicMax(&s_hi, steps[(q0 + t) * kStepCount + kStepNBid]);
    __syncthreads();
    const int64_t hi = s_hi < reach ? s_hi : reach;
    const int64_t first = (int64_t) blockIdx.x * BF_NB, stride = (int64_t) gridDim.x * BF_NB;
    if (first >= hi) return;
    // A fragments: rows r = warp * 16 + gid (+ 8): query q0 + r / 4, indexer head r % 4
    uint32_t qa[IDX_DIM / 16][4];
    int nbid[2];
    int64_t qrow[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int r = warp * 16 + gid + half * 8;
        qrow[half] = q0 + r / 4;
        nbid[half] = qrow[half] < nq ? steps[qrow[half] * kStepCount + kStepNBid] : 0;
        const float* qp = q_idx + (qrow[half] < nq ? qrow[half] : 0) * IDX_HEADS * IDX_DIM + (r % 4) * IDX_DIM;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k)
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                float2 v = make_float2(0.f, 0.f);
                if (qrow[half] < nq) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                qa[k][half + 2 * col] = bf2(v.x, v.y);
            }
    }
    // keys converted to BF16 as they are staged (NInfer stages BF16 keys): the next stage's rows load into registers
    // under this stage's MMAs, then go to the other buffer
    uint16_t* ksm = reinterpret_cast<uint16_t*>(bsm);
    constexpr int PF = BF_NB * IDX_DIM / 4 / 256;   // float4 a thread a stage
    float4 pf[PF];
    auto load = [&](int64_t b0) {
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t, row = e / (IDX_DIM / 4), c = (e % (IDX_DIM / 4)) * 4;
            pf[i] = b0 + row < hi ? __ldg(reinterpret_cast<const float4*>(pooled + (b0 + row) * ps + c))
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store = [&](int buf) {
        uint16_t* dst = ksm + buf * BF_NB * BF_KS;
#pragma unroll
        for (int i = 0; i < PF; ++i) {
            const int e = i * 256 + t, row = e / (IDX_DIM / 4), c = (e % (IDX_DIM / 4)) * 4;
            *reinterpret_cast<uint2*>(dst + row * BF_KS + c) = make_uint2(bf2(pf[i].x, pf[i].y), bf2(pf[i].z, pf[i].w));
        }
    };
    load(first);
    store(0);
    __syncthreads();
    int buf = 0;
    for (int64_t b0 = first; b0 < hi; b0 += stride) {
        const bool more = b0 + stride < hi;
        if (more) load(b0 + stride);
        const uint16_t* keys = ksm + buf * BF_NB * BF_KS;
        float acc[BF_NB / 8][4];
#pragma unroll
        for (int n = 0; n < BF_NB / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
            for (int n = 0; n < BF_NB / 8; ++n) {
                const uint16_t* kr = keys + (n * 8 + gid) * BF_KS + k * 16 + lid * 2;
                mma_bf16(acc[n], qa[k], *reinterpret_cast<const uint32_t*>(kr), *reinterpret_cast<const uint32_t*>(kr + 8));
            }
        }
        // Four lanes spaced four apart cover one query. Each keeps one of four 8-key fragments.
        // At each exchange the two partners keep opposite halves and send the other half.
        // Add heads 0+1 and 2+3 before combining the pairs, as in the full reductions.
        const bool high = (gid & 2) != 0, odd = (gid & 1) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v[2];
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const float x = fmaxf(acc[pair * 2][j], 0.f);
                const float y = fmaxf(acc[pair * 2 + 1][j], 0.f);
                v[pair] = (odd ? y : x) + __shfl_xor_sync(0xffffffffu, odd ? x : y, 4);
            }
            const float sum = (high ? v[1] : v[0]) + __shfl_xor_sync(0xffffffffu, high ? v[0] : v[1], 8);
            const int half = j / 2;
            const int64_t b = b0 + (gid & 3) * 8 + lid * 2 + (j & 1);
            if (qrow[half] < nq && b < nbid[half] && b < max_blocks)
                out[qrow[half] * max_blocks + b] = sum;
        }
        if (more) store(1 - buf);
        __syncthreads();
        buf = 1 - buf;
    }
}

// ===== END Apache-2.0 section =====

}  // namespace

// BF16 MMA needs compute capability 8.0; the kernel's shared memory is opted in once per device
bool qsa_block_scores_bf16_ready(const QsaShapes& s) {
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    static std::atomic<int> state[64];   // 0 unknown, 1 ready, 2 not
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    int st = state[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int major = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8 &&
                        cudaFuncSetAttribute(block_scores_bf16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BF_SMEM) == cudaSuccess;
        if (!ok) cudaGetLastError();
        st = ok ? 1 : 2;
        state[dev].store(st, std::memory_order_release);
    }
    return st == 1;
}

bool qsa_block_scores_bf16(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (nq > 65535 * BF_QT || pooled_stride < IDX_DIM || !qsa_block_scores_bf16_ready(s)) return false;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    // stripes of key stages per query tile: about four CTAs an SM over the call (NInfer's worker count)
    const int64_t tiles = (nq + BF_QT - 1) / BF_QT, stages = (reach + BF_NB - 1) / BF_NB;
    int64_t stripes = (4 * (int64_t) sms + tiles - 1) / tiles;
    if (stripes > stages / 8) stripes = stages / 8;   // at least eight stages a CTA: its queries' fragments amortized
    if (stripes < 1) stripes = 1;
    block_scores_bf16_kernel<<<dim3((unsigned) stripes, (unsigned) tiles), 256, BF_SMEM, (cudaStream_t) stream>>>(pooled, pooled_stride, q_idx, steps, nq, max_blocks,
                                                                                                              reach, scores);
    bf16_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_block_scores_bf16: %s, queries %lld, blocks %lld/%lld", cudaGetErrorString(e), (long long) nq, (long long) reach,
                           (long long) max_blocks);
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::kernels
