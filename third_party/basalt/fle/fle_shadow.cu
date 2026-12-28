// fle_shadow.cu - FLE code (MIT like the rest of FLE), M2d step S2a: shadow mode of the Basalt decode path.
//
// S5 (11.12.2026): with FLE's caches in q8_0 (-ctk q8_0 -ctv q8_0: K/V rows 544 bytes, indexer rows 272 bytes) the arena holds no K/V at all;
// Basalt's attention reads FLE's q8_0 rows (qsa_dec_attn mode 7), kv_post quantizes the new rows into them, the hand-over converts no K/V.  f16 caches keep the
// int8-64 arena below.  The shadow step (S2a) needs the f16 arena (it must not write FLE's cells).
//
//   fle_basalt_shadow_handover   copies FLE's cell state of ONE sequence into Basalt's arena (GDN state with transposition, conv history, K/V f16 -> int8-64 pages,
//                                indexer raw keys -> idx_pooled / idx_tail / idx_dead, PLE history of layer 1).  Everything, before every step (slow is allowed).
//   fle_basalt_shadow_step       one decode step T = 1 with Basalt's kernels on that arena and FLE's embedding row / PLE row (host rows, passed in);
//                                the logits go to a host buffer, FLE compares them with its own.  Basalt's own writes to the arena are thrown away by the next handover.
//   fle_basalt_check_handover    the handover kernels against host references (bit-exact).
//
// The chain is the call sequence of the M2c standalone program m2_full.cpp (Basalt-Port M2c, 10.12.2026), itself Basalt's record_layer / record_qsa / record_moe /
// record_head @ 07bf510c (MIT, Copyright (c) 2026 Jesús Gulfo; originated in Strata, MIT); kv_f16_to_q8 is Basalt's kv_append_q8_kernel with an f16 source
// (src/models/qwen4exp/kernels/kv_q8.cu, same rule) - see m2_hand.cu of the port.
#include "fle_weights.h"
#include "fle_nvfp4.h"   // fp4 variant: NVFP4 experts on the tensor-core tiles

#include "../../../include/fle_wurf.h"
#include "fle_vhead.h"    // the two-stage output head of the candidate lists (FLE_BASALT_VHEAD=1)
#include "fle_prompt.h"   // prefill stage 1b: the chain over a prompt ubatch's rows (fle_prompt.cu)

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain_neu.hpp"
#include "basalt/kernels/fle_fp4_rows.hpp"
#include "basalt/models/qwen4exp/kernels/fle_fp4_dense.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"   // V2: native_qsa_rms_norm_weighted
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/kernels/fle_schalter.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/kernels/ple.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "models/qwen4exp/kernels/resident_plan.cuh"   // V5c: resident_plan_block<true>
#include "basalt/models/qwen4exp/shape.hpp"

#define FLE_BASALT_EXPORT extern "C" __attribute__((visibility("default")))

namespace K = basalt::kernels;
using namespace fle_basalt;

// S5: FLE's q8_0 indexer rows (fle_q8.cu, built with --use_fast_math like ggml-cuda)
namespace fle_basalt_q8 {
void idx_cell_write_q8(const float* raw, const float* pooled_base, void* dst_base, long long row_bytes, const int32_t* d_pos, int t, cudaStream_t s);
void idx_cells_write_q8_dev(const float* raw, const float* pooled_base, void* dst_base, long long row_bytes, const int32_t* d_pos, int T, cudaStream_t s);
void idx_raw_q8(const void* src, long long row_bytes, float* dst, long long n, cudaStream_t s);
}  // namespace fle_basalt_q8

namespace {

constexpr int N = 2048, HC = 4, D = N * HC, LR = 256, NE = 256, KT = 8, MT = 8, NL = 40;
constexpr int NH = 16, NKV = 2, HD = 256, IQ = 4, ID = 128, S_ = 128, HV = 32, HK = 16, C = 8192, ZV = 4096, VOCAB = 248320;
constexpr float EPS = 1e-6f;
constexpr size_t GDN_FLOATS = (size_t) S_ * HV * S_ + (size_t) C * 3;   // 548.864: [r][h][c] state, then the conv history [C][3]
constexpr size_t GDN_S_FLOATS = (size_t) S_ * HV * S_;                  // 524.288
constexpr size_t PLE_HIST_FLOATS = 73728;                               // 9 rows x 8192

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CK(x) ck((x), #x)

template <class X>
X* dalloc_zero(size_t n) {
    X* p = nullptr;
    CK(cudaMalloc((void**) &p, n * sizeof(X) + 64));
    CK(cudaMemset(p, 0, n * sizeof(X) + 64));
    CK(cudaDeviceSynchronize());   // the memset runs on the default stream, which the library's non-blocking streams do not wait for: it must not land after their first write
    return p;
}

// ---------------------------------------------------------------------------------------------------------------- handover kernels
// FLE cache_s row [h][c][r] (flat h*16384 + c*128 + r) -> Basalt [r][h][c] (flat r*4096 + h*128 + c).  One 32 x 32 tile of one head per block.
__global__ void gdn_state_transpose_kernel(const float* __restrict__ src, float* __restrict__ dst) {
    __shared__ float tile[32][33];
    const int h = blockIdx.z, c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
    const int tx = threadIdx.x, ty = threadIdx.y;   // 32 x 8
#pragma unroll
    for (int j = 0; j < 32; j += 8) tile[ty + j][tx] = src[(size_t) h * 16384 + (size_t) (c0 + ty + j) * 128 + (r0 + tx)];   // [c][r]
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 32; j += 8) dst[(size_t) (r0 + ty + j) * 4096 + (size_t) h * 128 + (c0 + tx)] = tile[tx][ty + j];      // r = r0+ty+j, c = c0+tx
}

// K/V f16 -> int8-64 pages: Basalt's kv_append_q8 rule (scale = fp16(max|x| / 127), code = clamp(rint(x / stored scale), -127, 127)).
// One block = one 64-value group of one KV head of one cell, K (z even) or V (z odd); 64 threads.
__global__ void kv_f16_to_q8_kernel(const __half* __restrict__ k_src, const __half* __restrict__ v_src, int8_t* __restrict__ k_q, int8_t* __restrict__ v_q,
                                    uint16_t* __restrict__ k_scale, uint16_t* __restrict__ v_scale, const int32_t* __restrict__ table, int kv_heads,
                                    int head_dim, int page_size) {
    const long long pos = blockIdx.x;
    const int h = blockIdx.y, g = blockIdx.z >> 1, t = threadIdx.x;
    const bool is_v = (blockIdx.z & 1) != 0;
    const int groups = head_dim / 64;
    const float x = __half2float((is_v ? v_src : k_src)[pos * kv_heads * head_dim + h * head_dim + g * 64 + t]);   // FLE cell row: [kv_head][head_dim]
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const __half hs = __float2half_rn(amax / 127.0f);
    const float sf = __half2float(hs);
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const long long page = (long long) table[pos / page_size];
    const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
    (is_v ? v_q : k_q)[row * head_dim + g * 64 + t] = (int8_t) q;
    if (t == 0) (is_v ? v_scale : k_scale)[row * groups + g] = __half_as_ushort(hs);
}

// indexer raw keys: FLE row = [raw 128 | pooled 128] f16 per cell (row stride `ld` halves) -> f32 [cell][128]
__global__ void idx_raw_f16_to_f32_kernel(const __half* __restrict__ src, long long ld, float* __restrict__ dst, long long n_cells) {
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= n_cells * ID) return;
    const long long cell = i / ID, e = i % ID;
    dst[i] = __half2float(src[cell * ld + e]);
}

// the way back (S2b write-back): Basalt [r][h][c] (flat r*4096 + h*128 + c) -> FLE cache_s row [h][c][r] (flat h*16384 + c*128 + r)
__global__ void gdn_state_untranspose_kernel(const float* __restrict__ src, float* __restrict__ dst) {
    __shared__ float tile[32][33];
    const int h = blockIdx.z, c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
    const int tx = threadIdx.x, ty = threadIdx.y;   // 32 x 8
#pragma unroll
    for (int j = 0; j < 32; j += 8) tile[ty + j][tx] = src[(size_t) (r0 + ty + j) * 4096 + (size_t) h * 128 + (c0 + tx)];   // tile[r][c]
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 32; j += 8) dst[(size_t) h * 16384 + (size_t) (c0 + ty + j) * 128 + (r0 + tx)] = tile[tx][ty + j];    // c = c0+ty+j, r = r0+tx
}

// S2b double write: the new token's K (normed and rotated, in place in kcur) and V as f16 into FLE's cell row [kv_head][256]
__global__ void kv_cell_write_kernel(const float* __restrict__ kcur, const float* __restrict__ vcur, __half* __restrict__ k_dst, __half* __restrict__ v_dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < NKV * HD) {
        k_dst[i] = __float2half_rn(kcur[i]);
        v_dst[i] = __float2half_rn(vcur[i]);
    }
}

// S2b double write: the indexer raw key (first half of FLE's cell row), and the pooled key of a block that closes (second half of the block's last cell)
__global__ void idx_cell_write_kernel(const float* __restrict__ raw, const float* __restrict__ pooled, __half* __restrict__ dst) {
    const int e = threadIdx.x;
    dst[e] = __float2half_rn(raw[e]);
    if (pooled != nullptr) dst[ID + e] = __float2half_rn(pooled[e]);
}

// S4, rs_replay rows: FLE keeps the conv / PLE history as [column][channel] (channel fastest), the committed window in columns 0..ncol-1 and the pending columns behind it;
// Basalt keeps [channel][ncol] (time fastest).  The two copies convert in each direction (only the window columns; the pending columns are not touched).
__global__ void hist_from_replay_kernel(const float* __restrict__ src, float* __restrict__ dst, int channels, int ncol) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels * ncol) return;
    const int ch = i / ncol, t = i % ncol;
    dst[i] = src[(size_t) t * channels + ch];
}
__global__ void hist_to_replay_kernel(const float* __restrict__ src, float* __restrict__ dst, int channels, int ncol) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels * ncol) return;
    const int ch = i / ncol, t = i % ncol;
    dst[(size_t) t * channels + ch] = src[i];
}
void k_hist_from_replay(const void* src, float* dst, int channels, int ncol, cudaStream_t s) {
    hist_from_replay_kernel<<<(unsigned) ((channels * ncol + 255) / 256), 256, 0, s>>>((const float*) src, dst, channels, ncol);
}
void k_hist_to_replay(const float* src, void* dst, int channels, int ncol, cudaStream_t s) {
    hist_to_replay_kernel<<<(unsigned) ((channels * ncol + 255) / 256), 256, 0, s>>>(src, (float*) dst, channels, ncol);
}

// S4: the same two writes with the position read from device memory (*d_pos + t): the chain of a window can then be captured once per row count and launched as a CUDA graph
__global__ void kv_cell_write_dev_kernel(const float* __restrict__ kcur, const float* __restrict__ vcur, char* __restrict__ k_base, char* __restrict__ v_base, long long row_bytes,
                                         const int32_t* __restrict__ d_pos, int t) {
    if (t < d_pos[1]) return;   // rows FLE left pending were computed by FLE: their cells stay as FLE wrote them
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < NKV * HD) {
        const long long pos = (long long) *d_pos + t;
        ((__half*) (k_base + pos * row_bytes))[i] = __float2half_rn(kcur[i]);
        ((__half*) (v_base + pos * row_bytes))[i] = __float2half_rn(vcur[i]);
    }
}
__global__ void idx_cell_write_dev_kernel(const float* __restrict__ raw, const float* __restrict__ pooled_base, char* __restrict__ dst_base, long long row_bytes, const int32_t* __restrict__ d_pos, int t) {
    if (t < d_pos[1]) return;
    const int e = threadIdx.x;
    const long long pos = (long long) *d_pos + t;
    __half* dst = (__half*) (dst_base + pos * row_bytes);
    dst[e] = __float2half_rn(raw[e]);
    if (pos % 4 == 3) dst[ID + e] = __float2half_rn(pooled_base[(pos / 4) * (long long) ID + e]);
}

// S4 test aid (FLE_BASALT_TEST_HOG=<ms>): a kernel that holds `n_blocks` SMs completely for the given time, launched right before the first window.  mid_chain / hc_fused then cannot get all their CTAs
// resident; their bounded waits must give up with the sticky word (wait_abort) and the host must fail the window instead of hanging.
__global__ void hog_kernel(unsigned long long ns) {
    extern __shared__ unsigned char dyn[];
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < ns);
    if (threadIdx.x == 1023 && ns == 0) dyn[0] = 1;
}

// ---------------------------------------------------------------------------------------------------------------- V2f: candidate lists of the window's output rows
// FLE_SAMPLE_TOPK's host scan keeps the first k elements of the total order "logit descending, smaller token id first on equal logits" (the float compare treats -0 == +0).
// The same order as one 64-bit key per element: the high word is the logit's bits mapped to an unsigned order (-0 folded onto +0), the low word ~id.  Keys are unique (ids are),
// key 0 never occurs for a real element (low word >= 1 for id < 2^32 - 1) and marks an empty slot.  Only integer compares: no float rounding, no fast-math effects.
// Pass 1 (kand_part_kernel): block b of a row takes 2048 logits (8 warps x 256), each warp keeps its top k by a tournament (k rounds of a warp-wide max), warp 0 merges the 8 lists
// into the block's top k.  Pass 2 (kand_final_kernel, one block per row): 32 -> 8 -> 1 warps merge the block lists into the row's top k; the values are read back from the
// logits row itself (the exact bits, -0 included).
constexpr int KAND_MAX = FLE_BASALT_CAND_MAX;   // 64
constexpr int KAND_CH = 2048;                   // logits per block of pass 1
constexpr int KAND_STRIDE = 2 * KAND_MAX + 4;   // int32 words per output row in the read-back block: ids, values, NaN word, padding
constexpr int KAND_NB_MAX = 128;                // pass 2 holds at most 128 block lists (n_vocab <= 262144)

__device__ __forceinline__ unsigned long long kand_key(unsigned int u, int id) {
    if ((u & 0x7fffffffu) == 0u) u = 0u;                         // -0 -> +0
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);               // float order -> unsigned order
    return ((unsigned long long) u << 32) | (unsigned long long) (0xffffffffu - (unsigned int) id);
}

// the warp's top k of the PER keys each lane holds (k <= KAND_MAX); lane 0 writes out[0..k) in descending order (0 = fewer than k keys)
template <int PER>
__device__ __forceinline__ void kand_warp_top(unsigned long long (&v)[PER], int k, unsigned long long* out) {
    const int lane = threadIdx.x & 31;
    unsigned long long best = 0ull;
    int bi = 0;
#pragma unroll
    for (int e = 0; e < PER; ++e) if (v[e] > best) { best = v[e]; bi = e; }
    for (int r = 0; r < k; ++r) {
        unsigned long long m = best;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const unsigned long long t = __shfl_xor_sync(0xffffffffu, m, o);
            m = t > m ? t : m;
        }
        if (m == 0ull) {   // no key left in the warp: the rest of the list is empty
            if (lane == 0)
                for (; r < k; ++r) out[r] = 0ull;
            break;
        }
        if (lane == 0) out[r] = m;
        if (m != 0ull && best == m) {   // the one lane that holds it (keys are unique)
#pragma unroll
            for (int e = 0; e < PER; ++e) if (e == bi) v[e] = 0ull;
            best = 0ull;
            bi = 0;
#pragma unroll
            for (int e = 0; e < PER; ++e) if (v[e] > best) { best = v[e]; bi = e; }
        }
    }
}

__global__ void __launch_bounds__(256) kand_part_kernel(const float* __restrict__ logits, int n_vocab, int k, unsigned long long* __restrict__ part, int32_t* __restrict__ nan_rows,
                                                         const float* __restrict__ thr) {
    // thr (FLE_BASALT_VHEAD, else null): the output rows' thresholds; an entry below its row's is an upper bound under the k-th largest logit, never a candidate
    __shared__ unsigned long long sm[8 * KAND_MAX];
    const int row = blockIdx.y;
    const unsigned int* l = (const unsigned int*) (logits + (size_t) row * n_vocab);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = blockIdx.x * KAND_CH + warp * 256;
    unsigned long long v[8];
    bool nan = false;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int id = base + e * 32 + lane;
        v[e] = 0ull;
        if (id < n_vocab) {
            const unsigned int u = l[id];
            nan |= (u & 0x7fffffffu) > 0x7f800000u;
            v[e] = thr != nullptr && __uint_as_float(u) < thr[row] ? 0ull : kand_key(u, id);
        }
    }
    if (nan) nan_rows[row] = 1;
    kand_warp_top<8>(v, k, sm + warp * KAND_MAX);
    __syncthreads();
    if (warp == 0) {
        unsigned long long w[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const int s = e * 32 + lane;   // slot of sm: warp s / KAND_MAX, rank s % KAND_MAX
            w[e] = (s & (KAND_MAX - 1)) < k ? sm[s] : 0ull;
        }
        kand_warp_top<16>(w, k, part + ((size_t) row * gridDim.x + blockIdx.x) * KAND_MAX);
    }
}

__global__ void __launch_bounds__(1024) kand_final_kernel(const float* __restrict__ logits, int n_vocab, int nb, int k, const unsigned long long* __restrict__ part,
                                                          int32_t* __restrict__ nan_rows, int32_t* __restrict__ out) {
    __shared__ unsigned long long a[32 * KAND_MAX];
    __shared__ unsigned long long b[8 * KAND_MAX];
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned long long* p = part + (size_t) row * nb * KAND_MAX;
    const int n_in = nb * KAND_MAX;
    {
        unsigned long long v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int s = warp * 256 + e * 32 + lane;
            v[e] = (s < n_in && (s & (KAND_MAX - 1)) < k) ? p[s] : 0ull;
        }
        kand_warp_top<8>(v, k, a + warp * KAND_MAX);
    }
    __syncthreads();
    if (warp < 8) {
        unsigned long long v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int s = warp * 256 + e * 32 + lane;   // 4 lists of a per warp
            v[e] = (s & (KAND_MAX - 1)) < k ? a[s] : 0ull;
        }
        kand_warp_top<8>(v, k, b + warp * KAND_MAX);
    }
    __syncthreads();
    if (warp == 0) {
        unsigned long long v[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const int s = e * 32 + lane;
            v[e] = (s & (KAND_MAX - 1)) < k ? b[s] : 0ull;
        }
        kand_warp_top<16>(v, k, a);
    }
    __syncthreads();
    int32_t* o = out + (size_t) row * KAND_STRIDE;
    if ((int) threadIdx.x < k) {
        const unsigned long long key = a[threadIdx.x];
        int32_t id = -1;
        float val = -INFINITY;
        if (key != 0ull) {
            id = (int32_t) (0xffffffffu - (unsigned int) (key & 0xffffffffull));
            val = logits[(size_t) row * n_vocab + id];
        }
        o[threadIdx.x] = id;
        ((float*) o)[KAND_MAX + threadIdx.x] = val;
    }
    if (threadIdx.x == 0) {
        o[2 * KAND_MAX] = nan_rows[row];
        nan_rows[row] = 0;   // pass 1 of the next window starts clean
    }
}

// FLE_BASALT_KAND_LISTE: both passes in one from the list the exact pass of the coarse output head leaves (q80_vhead.cu): only the rows that were scored exactly, a few hundred a
// row.  One block a row.  Up to 512 keys are one warp's; more go in rounds of 7 x 512 fresh keys, warp 7 carries the best k so far, warp 0 merges.  The same keys and the same order
// as kand_part_kernel's, so the same lists; words [2 KAND_MAX] and [+ 1]: a listed logit is a NaN, the largest deviation from the screened values in margins (float bits).
__global__ void __launch_bounds__(256) kand_liste_kernel(const float* __restrict__ logits, int n_vocab, int k, const K::Q80pLists* __restrict__ lists, int col0,
                                                          int32_t* __restrict__ out) {
    constexpr int FRISCH = 7 * 512;
    static_assert(8 * KAND_MAX == 512);
    __shared__ unsigned long long b[8 * KAND_MAX];
    __shared__ unsigned long long best[KAND_MAX];
    const int row = blockIdx.x, col = col0 + row, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = lists->n[col];
    const unsigned long long* p = K::q80p_list_keys(lists) + (size_t) col * n_vocab;
    unsigned long long v[16];
    if (n <= 512) {
        if (warp == 0) {
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const int s = e * 32 + lane;
                v[e] = s < n ? p[s] : 0ull;
            }
            kand_warp_top<16>(v, k, best);
        }
    } else {
        if (threadIdx.x < KAND_MAX) best[threadIdx.x] = 0ull;
        for (int off = 0; off < n; off += FRISCH) {
            __syncthreads();
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const int s = e * 32 + lane, q = off + warp * 512 + s;
                if (warp < 7) v[e] = q < n ? p[q] : 0ull;
                else v[e] = s < k ? best[s] : 0ull;
            }
            kand_warp_top<16>(v, k, b + warp * KAND_MAX);
            __syncthreads();
            if (warp == 0) {
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    const int s = e * 32 + lane;   // the 8 lists of b
                    v[e] = (s & (KAND_MAX - 1)) < k ? b[s] : 0ull;
                }
                kand_warp_top<16>(v, k, best);
            }
        }
    }
    __syncthreads();
    int32_t* o = out + (size_t) row * KAND_STRIDE;
    if ((int) threadIdx.x < k) {
        const unsigned long long key = best[threadIdx.x];
        int32_t id = -1;
        float val = -INFINITY;
        if (key != 0ull) {
            id = (int32_t) (0xffffffffu - (unsigned int) (key & 0xffffffffull));
            val = logits[(size_t) row * n_vocab + id];
        }
        o[threadIdx.x] = id;
        ((float*) o)[KAND_MAX + threadIdx.x] = val;
    }
    if (threadIdx.x == 0) {
        o[2 * KAND_MAX] = lists->nan[col];
        o[2 * KAND_MAX + 1] = lists->worst;
    }
}

// V2f bundled head: one upload of [segments] into a device staging block, this kernel places the segments (int32 words)
struct KopfSeg {
    void* dst;
    int32_t off;
    int32_t n;
};
struct KopfArgs {
    KopfSeg seg[5];
};
__global__ void kopf_scatter_kernel(const uint32_t* __restrict__ src, KopfArgs a) {
    const KopfSeg sg = a.seg[blockIdx.y];
    uint32_t* d = (uint32_t*) sg.dst;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < sg.n; i += gridDim.x * blockDim.x) d[i] = src[sg.off + i];
}

void k_gdn_transpose(const float* src, float* dst, cudaStream_t s) {
    gdn_state_transpose_kernel<<<dim3(4, 4, HV), dim3(32, 8), 0, s>>>(src, dst);
}
void k_gdn_untranspose(const float* src, float* dst, cudaStream_t s) {
    gdn_state_untranspose_kernel<<<dim3(4, 4, HV), dim3(32, 8), 0, s>>>(src, dst);
}
void k_kv_to_q8(const void* k, const void* v, int ncell, int8_t* kq, int8_t* vq, uint16_t* ks, uint16_t* vs, const int32_t* table, cudaStream_t s) {
    if (ncell <= 0) return;
    kv_f16_to_q8_kernel<<<dim3((unsigned) ncell, NKV, (unsigned) (HD / 64 * 2)), 64, 0, s>>>((const __half*) k, (const __half*) v, kq, vq, ks, vs, table, NKV, HD, 4);
}
void k_idx_raw(const void* src, long long ld, float* dst, long long n, cudaStream_t s) {
    if (n <= 0) return;
    idx_raw_f16_to_f32_kernel<<<(unsigned) ((n * ID + 255) / 256), 256, 0, s>>>((const __half*) src, ld, dst, n);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------- the shadow
namespace fle_basalt {

struct Qst {
    int8_t *k_q = nullptr, *v_q = nullptr;
    uint16_t *k_scale = nullptr, *v_scale = nullptr;
    int32_t* page_table = nullptr;
    float *idx_tail = nullptr, *idx_dead = nullptr, *idx_pooled = nullptr;
    int32_t* idx_block_pos = nullptr;
    float *w_raw = nullptr, *w_snap = nullptr;   // S4 window: raw indexer keys of the window rows [MT][128] and the tail snapshot [3][128] (the commit reads them)
};

struct Shadow {
    int gpu = 0;
    int64_t max_cells = 0, n_pages = 0, max_blocks = 0, cap = 0;
    const Weights* W = nullptr;
    K::QsaShapes S;
    cudaStream_t cs = nullptr, qs[3] = {}, side = nullptr;
    cudaEvent_t qev[5] = {}, ev_pair = nullptr, ev_join = nullptr;
    cudaEvent_t ev_t0 = nullptr, ev_t1 = nullptr;   // S4: GPU time of the chain of a window
    cudaEvent_t ev_rg = nullptr;                    // FLE_BASALT_SHEXP_ZWEIG: the router's launch, which also dotted the shared expert's gate input
    uint32_t* route_done = nullptr;                 // FLE_BASALT_ROUTER=2: arrival counter of the fused router kernel (zeroed once, its last block resets it)
    cudaEvent_t ev_zellen = nullptr;                // FLE_BASALT_QSA_FENSTER: the indexer cells of a QSA layer are written
    cudaStream_t ple_s[2] = {};                     // FLE_BASALT_PLE_NEBEN: layer 1's PLE projections (key, value), at the main stream's priority
    cudaEvent_t ev_ple[3] = {};                     // fork, key done, value done
    double ms_launch = 0, ms_gpu = 0;
    int32_t* d_pos0 = nullptr;                      // S4: device word, position of the first row of the running step (read by the double-write kernels)
    std::vector<int32_t> h_pos0;                    // host staging of it
    // S4: the chain of a window of T rows as a CUDA graph (FLE_BASALT_GRAPH=0: off).  gstate: 0 never run, 1 run once (warm: lazy module loads are done), 2 graph ready, -1 capture failed
    cudaGraphExec_t gexec[MT + 1] = {};
    int gstate[MT + 1] = {};
    bool use_graph = true;
    const void* gsig[6] = {};                       // FLE cache pointers the graphs were captured with
    uint64_t n_graph_launch = 0, n_graph_capture = 0;
    bool explicit_apply = false;   // FLE_BASALT_EXPLICIT=1: the explicit apply after every layer (M2c check form) instead of the fused form

    // arena
    float* gdn = nullptr;          // 30 x GDN_FLOATS
    int gi[NL], qi[NL];
    Qst q[NL];
    uint16_t* dummy = nullptr;
    float* raw32 = nullptr;        // [max_cells][128] scratch of the indexer hand-over

    // window buffers (shared by all layers: they run one after the other on cs)
    float *R, *inj, *inj2, *inj3, *mixed, *mixed2, *mixed3, *lo, *rs, *xn, *bo, *z, *logits, *sh_g, *wts, *parts, *shared, *moe_out, *sh_gate, *sh_up;
    float *qkv, *hh, *gate, *beta;
    void *xq, *nat_xq, *scratch;
    int32_t *ids, *plan;
    uint32_t* plan_err;
    long long capx, ptr_off;
    float *qfull, *qcur, *kcur, *vcur, *idx_raw, *qidx, *scores, *attn, *attn32, *attn_scratch, *tail_snap;
    int32_t *sel, *step, *pos;
    float *emb, *ple_emb, *ple_hist, *ple_key, *ple_value, *ple_gate, *ple_gated, *ple_norm, *ple_conv;
    void* ple_scratch;
    float *head_mixed, *head_logits;
    float* zero;
    float* ple_snap;               // [MT][73728]
    float* ple_win;                // 2*MT*D

    int valid_pos = -1;            // position the arena is valid for (= number of tokens whose state it holds)
    uint64_t n_handover = 0, n_step = 0, n_writeback = 0;
    double ms_handover = 0, ms_step = 0, ms_writeback = 0;

    // S2b
    fle_basalt_cells fc{};         // FLE's cell pointers of the last hand-over (K/V/indexer rows are written there by the double write)
    bool dbl = false;              // the running step writes the f16 cells of FLE as well
    // S5: FLE's K/V and indexer caches are q8_0 (rows 544 / 272 bytes).  Then the arena holds no K/V: the attention reads FLE's q8_0 rows, kv_post
    // writes the new rows straight into them (ggml's quantize rule), the indexer rows are written as q8_0.  Fixed by the first hand-over (the arena is made then).
    bool fq8 = false;
    int rot = 0;                   // S5: FLE's Hadamard rotation of the q8_0 cells (fle_basalt_cells::rot): bit 0 K and the query (256), bit 1 V and the output (64)
    int cur_pos = 0;               // position of the running step
    const void* dev_checked = nullptr;   // the last logits_dev pointer that was checked to be device memory of this GPU
    std::vector<int32_t> hs, hp;   // step rows (host, reused)

    // S4: windows of 2..8 rows (the verification window of the MTP draft, plus the rows FLE left pending)
    int T = 1;                     // rows of the running step (1: in place as in S2b, 2..8: window, state written only by the commit)
    float *wg_qkv = nullptr, *wg_hh = nullptr, *wg_gate = nullptr, *wg_beta = nullptr;   // per GDN layer: [MT][C], [MT][C], [MT][HV], [MT][HV]
    int32_t *d_nkeep = nullptr, *d_cpos = nullptr;
    float* ple_hist0 = nullptr;    // PLE history before the window (a commit with n_keep = 0 restores it)
    int n_gdn = 0, n_qsa = 0;
    int win_rows = 0;              // rows of the uncommitted window: GDN / conv / PLE state is the one BEFORE them, K/V and the indexer already hold them
    int win_pos0 = 0;
    K::GdnCommitLayers cga;
    K::QsaCommitLayers cqa;
    std::vector<int32_t> hcp, hnk;
    uint64_t n_window = 0, n_commit = 0, n_commit_partial = 0;
    // S6: a window that hits a wait_abort is rolled back and run again
    uint64_t n_wait = 0;           // windows that hit a wait_abort (each rolled back)
    uint64_t n_retry = 0;          // reruns after a rollback

    // V2 (Marble): the MTP draft layer's own indexer state and input buffers (allocated at the first draft step)
    Qst mq;
    bool mq_ready = false;
    float *mtp_en = nullptr, *mtp_hn = nullptr, *mtp_ye = nullptr, *mtp_yh = nullptr;
    float* mtp_hin = nullptr;         // V2c: the rows' h input on the device [MT][8192]
    float* mtp_lrow = nullptr;        // V2c: the step's logits row on the device [248320] (then copied to FLE's output tensor)
    void* mtp_xq = nullptr;
    uint64_t n_mtp = 0;
    // V2c: the draft layer's indexer state across calls, like the main window: committed up to mq_valid (cells 0..mq_valid-1); a catch-up window of mq_win_rows rows at mq_win_pos0
    // appended on top (snapshot of the tail before it in mq.w_snap, raw keys in mq.w_raw); or a chain of mq_chain_n draft steps from mq_chain_pos0 (snapshot in mq.w_snap)
    int mq_valid = -1, mq_win_pos0 = -1, mq_win_rows = 0, mq_chain_pos0 = -1, mq_chain_n = 0;
    int32_t* d_mcpos = nullptr;
    std::vector<int32_t> hmcp;
    const void* voc_w = nullptr;      // FLE's shortlist head fle_mtp_vocab_w (Q8_0 [n][2048], device, in place)
    const int32_t* voc_ids = nullptr; // FLE's fle_mtp_vocab_ids (device, ascending token ids)
    int voc_n = 0, voc_type = kQ8_0;
    uint16_t* voc_emb16 = nullptr;    // the same rows as BF16 in pinned host memory (token_embd BF16: the 16 GB quant), read by the GPU over the bus, 4 KB a step
    // FLE_MTP_VOCAB_KONTEXT: own copy of the shortlist with room for voc_room context tokens behind the voc_base fixed rows (ring); voc_n = rows in use
    uint8_t* voc_w_own = nullptr;
    int32_t* voc_ids_own = nullptr;
    int voc_base = 0, voc_room = 0, voc_next = 0;
    size_t voc_rw = 0, voc_re = 0;    // bytes per row of the head and of the embedding
    std::vector<uint8_t> voc_in;      // [VOCAB] 1 = in the list
    std::vector<int32_t> voc_ring;    // token id per context row
    float* voc_logits = nullptr;      // [MT][voc_n]
    uint8_t* voc_emb = nullptr;       // V2c-B: the shortlist's token_embd rows (Q8_0, [voc_n][2176]) on the device: the chain feeds its own tokens back without the host
    int32_t* d_tok = nullptr;         // V2c-B: [8] token ids of the chain, [8..15] their shortlist rows
    std::vector<int32_t> h_tok;
    int32_t* h_tok_pin = nullptr;    // early stop of the draft chain: pinned copy of d_tok
    cudaEvent_t ev_tok = nullptr;
    void* wurf_teil = nullptr;       // FLE_BASALT_MTP_WURF_B: device [WURF_BL_MAX] the blocks' shares of a draw
    uint32_t* wurf_da = nullptr;     // device: their arrival counter (zeroed once, the last block resets it)
    uint32_t wort_nr = 0;            // FLE_BASALT_MTP_WORT: number of the last draw; its kernel writes it behind the results in h_tok_pin
    cudaEvent_t ev_nach = nullptr;   // FLE_BASALT_MTP_NACH: the catch-up has read the caller's rows
    uint64_t n_mtp_nach = 0, n_mtp_wort = 0;   // catch-ups the host did not wait for, draws read by their word
    int32_t* d_chain_in = nullptr;    // V2c-B: step / pos / d_pos0 rows of the chain's later steps, uploaded once before the chain (then device copies, no host wait)
    std::vector<int32_t> h_chain_in;
    uint64_t n_mtp_catchup = 0, n_mtp_step = 0, n_mtp_rebuild = 0, n_mtp_commit = 0, n_mtp_chain = 0;
    double ms_mtp_catchup = 0, ms_mtp_step = 0;
    double ms_window = 0, ms_commit = 0;
    // V2w (Marble, Pruefrunde, 14.12.2026): the commit of a window on its own low-priority stream, issued as soon as the host knows n_keep (the server's seq_rm right after the
    // acceptance), so it runs beside the draft instead of in front of the next window (FLE_BASALT_COMMIT_NEBEN=1, default off; Basalt's verify/commit.cpp: the commit graph
    // "trickles beside the draft").  Same kernels, same inputs: the committed state is bit-identical, only its place on the timeline moves.  Every entry that reads or
    // writes the committed state joins it first (commit_join); the draft layer's steps touch none of it (own indexer state s.mq, own d_mcpos, scratch rows only).
    cudaStream_t cm = nullptr;
    cudaEvent_t ev_cfork = nullptr, ev_cjoin = nullptr;
    bool commit_neben = false, cjoin_open = false;
    uint64_t n_commit_neben = 0, n_cjoin = 0;
    double ms_wsync = 0;           // V2w: host time of the device wait at the start of a window (the commit, when it ran in front of the window, sits in it)
    // V2w, FLE_BASALT_PDL=1 (default off): the chain recorded as Basalt's verify window records it (verify/record_layer.cpp): programmatic dependent launch (pdl.hpp) for
    // the hc reads, the mid chain and the router of the GDN layers' and every layer's FFN read, the read in front of a mid chain lets it in early (next_early), and the mid
    // chains of one chain count their ordinal (mid_ord: only the first zeroes the hand-off counters, the others alternate the two sets) instead of a memset in front of
    // each.  pdl_wait() in every such kernel keeps the bits of the plain launch; the QSA layers, the PLE rows, the experts, the combine and the head stay plain launches.
    bool pdl = false;
    bool pdl_run = false;          // set by run_step for its chain only (the MTP draft's ffn_part calls stay plain)
    int mid_ord = 0;
    bool mid_neu = false;          // FLE_BASALT_MID_KERN: every GDN layer's middle on the newer kernel (one chain, one set of counters)
    bool mid_fp4 = false;          // FLE_BASALT_DENSE_FP4: every GDN layer's middle reads its projections as NVFP4 rows
    cudaStream_t s_vor = nullptr;                       // FLE_BASALT_MID_VORAB: the coming layer's weights into the L2, beside the main stream
    cudaEvent_t ev_vor = nullptr, ev_vor_da = nullptr;  // ... its fork, and its last launch (joined before the last layer's combine: a graph's streams must end joined)
    bool vor_offen = false;
    // V2f: candidate lists of the output rows and the bundled head (allocated at the first window that asks for them)
    unsigned long long* kand_part = nullptr;   // device [MT][KAND_NB_MAX][KAND_MAX]: the block lists of pass 1
    int32_t* kand_nan = nullptr;               // device [MT]: a row held a NaN (pass 1 sets, pass 2 reads and clears)
    int32_t* kand_out = nullptr;               // device [MT][KAND_STRIDE]
    int32_t* kand_host = nullptr;              // pinned [MT][KAND_STRIDE]
    uint32_t* kopf_dev = nullptr;              // device staging of the bundled head
    uint32_t* kopf_host = nullptr;             // pinned staging of the bundled head
    size_t kopf_words = 0;
    uint64_t n_kand = 0, n_kopf = 0;
    EntwurfKopf ek;                            // FLE_BASALT_MTP_KOPF: the draft layer's shortlist head in two stages (fle_vhead.h)
    VHead vh;                                  // FLE_BASALT_VHEAD=1: the two-stage head of windows with candidate lists (fle_vhead.h)
    // FLE_BASALT_FRUEH (26.12.2026): the host off the way between two windows.  FLE launches the next window as soon as the drafts are known (fle_basalt_window_run, frueh = 1) and the
    // draft layer's catch-up and first row behind it (fle_basalt_vorgriff); the calls that would have started them take them over.
    static constexpr int STAU = 32, STAU_ZEILE = 4608;   // tokens, bytes each: a Q8_0 row of the head, one of the embedding (2176), the id
    struct Frueh {
        bool offen = false;                // a window is launched and nobody has waited for it
        fle_basalt_window_step_args a{};   // its arguments (the rows themselves: kopf_host)
        double t0 = 0;
        cudaEvent_t ev_ende = nullptr;     // the window's outputs are there; behind it on cs: the draft layer
        bool dahinter = false;             // the draft layer was launched behind the window: the window's scratch rows are gone, its end is ev_ende
        bool gabel_da = false;             // ev_cfork was recorded at the window's end: its commit does not wait for the draft layer behind it
        // the draft layer behind the window
        int stufe = 0;                     // 0 nothing, 1 launched, 2 the catch-up was taken over
        int T = 0, P = 0;
        const float* h_fle = nullptr;      // FLE's h rows of the window (device)
        fle_basalt_cells cells{};
        uint32_t* host = nullptr;          // pinned staging of the rows' words, uploaded on `hoch` while the window runs
        uint32_t* dev = nullptr;
        int32_t* kette = nullptr;          // pinned staging of the chain's later rows (h_chain_in)
        uint8_t* stau = nullptr;           // pinned staging of the context tokens that join the shortlist while the stream computes the row ahead
        cudaStream_t hoch = nullptr;
        cudaEvent_t ev_hoch = nullptr;
        int32_t* wahl = nullptr;           // device: [0] accepted drafts, [1] the token drawn next, [2] its shortlist row (-1: not in the list), [8..15] the kept rows' positions
        volatile int32_t* pin = nullptr;   // pinned: the same three words, [16] the number of the draw
        uint32_t nr = 0;
        float *raw = nullptr, *snap = nullptr;   // the first draft row's raw key and tail snapshot (w_raw / w_snap keep the catch-up's until the row is taken)
        int punkte = 0, pause = 0;         // hits and misses: too many misses pause the draw ahead
        double t_fenster = 0, t_kette = 0; // when the host saw the last window's and the last chain's end
        double ms_vor = 0, ms_nach = 0;
        static void luecke(double& summe, uint64_t& n, double ms) { if (ms < 4.0) { summe += ms; ++n; } }   // (longer: another request came between)
        uint64_t n_vor = 0, n_nach = 0, n_fenster = 0, n_genommen = 0, n_weg = 0, n_anders = 0, n_ohne = 0, n_start = 0, n_nachhol = 0, n_treffer = 0, n_fehl = 0, n_fertig = 0;
    } fr;
    // Prefill stage 1b (fle_basalt_prompt_run): the chain over a prompt ubatch's rows, made at the first prompt ubatch
    Prompt* prompt = nullptr;
    bool prompt_tried = false;
    std::string prompt_why;
    uint64_t n_prompt = 0, n_prompt_rows = 0, n_prompt_check = 0;
    double ms_prompt = 0;

    ~Shadow() {
        cudaSetDevice(gpu);
        if (prompt) prompt_free(prompt);
        auto fr = [](void* p) { if (p) cudaFree(p); };
        fr(kand_part); fr(kand_nan); fr(kand_out); fr(kopf_dev);   // V2f
        if (kand_host) cudaFreeHost(kand_host);
        if (kopf_host) cudaFreeHost(kopf_host);
        fr(gdn); fr(raw32); fr(dummy);
        fr(wg_qkv); fr(wg_hh); fr(wg_gate); fr(wg_beta); fr(d_nkeep); fr(d_cpos); fr(ple_hist0); fr(d_pos0);
        for (auto& g : gexec) if (g) cudaGraphExecDestroy(g);
        for (auto& x : q) { fr(x.k_q); fr(x.v_q); fr(x.k_scale); fr(x.v_scale); fr(x.page_table); fr(x.idx_tail); fr(x.idx_dead); fr(x.idx_pooled); fr(x.idx_block_pos); fr(x.w_raw); fr(x.w_snap); }
        fr(mq.idx_tail); fr(mq.idx_dead); fr(mq.idx_pooled); fr(mq.idx_block_pos); fr(mq.w_raw); fr(mq.w_snap);   // V2
        fr(mtp_en); fr(mtp_hn); fr(mtp_ye); fr(mtp_yh); fr(mtp_xq); fr(d_mcpos); fr(voc_logits); fr(voc_emb); if (voc_emb16) cudaFreeHost(voc_emb16);
        fr(voc_w_own); fr(voc_ids_own); fr(d_tok); fr(d_chain_in); fr(mtp_hin); fr(mtp_lrow);
        for (void* p : {(void*) R, (void*) inj, (void*) inj2, (void*) inj3, (void*) mixed, (void*) mixed2, (void*) mixed3, (void*) lo, (void*) rs, (void*) xn, (void*) bo,
                        (void*) z, (void*) logits, (void*) sh_g, (void*) wts, (void*) parts, (void*) shared, (void*) moe_out, (void*) sh_gate, (void*) sh_up, (void*) qkv,
                        (void*) hh, (void*) gate, (void*) beta, xq, nat_xq, scratch, (void*) ids, (void*) plan, (void*) plan_err, (void*) qfull, (void*) qcur, (void*) kcur,
                        (void*) vcur, (void*) idx_raw, (void*) qidx, (void*) scores, (void*) attn, (void*) attn32, (void*) attn_scratch, (void*) tail_snap, (void*) sel,
                        (void*) step, (void*) pos, (void*) emb, (void*) ple_emb, (void*) ple_hist, (void*) ple_key, (void*) ple_value, (void*) ple_gate, (void*) ple_gated,
                        (void*) ple_norm, (void*) ple_conv, ple_scratch, (void*) head_mixed, (void*) head_logits, (void*) zero, (void*) ple_snap, (void*) ple_win})
            fr(p);
        for (cudaStream_t s : {cs, qs[0], qs[1], qs[2], side, cm}) if (s) cudaStreamDestroy(s);
        for (cudaEvent_t e : {qev[0], qev[1], qev[2], qev[3], qev[4], ev_pair, ev_join, ev_t0, ev_t1, ev_cfork, ev_cjoin, ev_tok}) if (e) cudaEventDestroy(e);
        for (cudaStream_t s : ple_s) if (s) cudaStreamDestroy(s);
        for (cudaEvent_t e : {ev_zellen, ev_ple[0], ev_ple[1], ev_ple[2]}) if (e) cudaEventDestroy(e);
        if (ev_rg) cudaEventDestroy(ev_rg);
        if (s_vor) cudaStreamDestroy(s_vor);
        for (cudaEvent_t e : {ev_vor, ev_vor_da}) if (e) cudaEventDestroy(e);
        fr(route_done);
        if (h_tok_pin) cudaFreeHost(h_tok_pin);
        fr(wurf_teil); fr(wurf_da);
        if (ev_nach) cudaEventDestroy(ev_nach);
        fr(this->fr.dev); fr(this->fr.wahl); fr(this->fr.raw); fr(this->fr.snap);   // FLE_BASALT_FRUEH
        if (this->fr.host) cudaFreeHost(this->fr.host);
        if (this->fr.kette) cudaFreeHost(this->fr.kette);
        if (this->fr.stau) cudaFreeHost(this->fr.stau);
        if (this->fr.pin) cudaFreeHost((void*) this->fr.pin);
        if (this->fr.hoch) cudaStreamDestroy(this->fr.hoch);
        for (cudaEvent_t e : {this->fr.ev_ende, this->fr.ev_hoch}) if (e) cudaEventDestroy(e);
    }
};

void shadow_free(Shadow* s) { delete s; }

}  // namespace fle_basalt

namespace {

void fenster_weg(fle_basalt_ctx* ctx);   // FLE_BASALT_FRUEH, below: drops a window that was launched ahead

// V2w: everything after this on cs waits for the window commit that runs on s.cm (no host wait; a no-op when no commit is open there)
void commit_join(Shadow& s) {
    if (!s.cjoin_open) return;
    CK(cudaStreamWaitEvent(s.cs, s.ev_cjoin, 0));
    s.cjoin_open = false;
    ++s.n_cjoin;
}

Shadow* make_shadow(fle_basalt_ctx* ctx, bool fq8) {
    std::unique_ptr<Shadow> up(new Shadow());
    Shadow& s = *up;
    s.gpu = ctx->gpu;
    s.fq8 = fq8;
    s.W = ctx->w;
    CK(cudaSetDevice(s.gpu));
    {
        static bool done = false;
        if (!done) {
            K::hc_fused_init();
            K::mid_chain_init();
            done = true;
        }
    }
    if (!K::hc_fused_supported()) throw std::runtime_error("hc_fused_supported() = false");
    const Weights& W = *ctx->w;
    if ((int) W.layers.size() != NL || W.head.w == nullptr || W.ple1.key_bf16 == nullptr) throw std::runtime_error("weights not built for the whole model (40 layers, head, PLE)");
    // FLE_BASALT_MID_KERN: the kernels of the layers' projection types are loaded here, outside any capture; all layers or none take the newer build
    s.mid_neu = K::mid_chain_neu_stufe() > 0;
    for (const Layer& L : W.layers) {
        if (L.qsa || !s.mid_neu) continue;
        s.mid_neu = K::mid_chain_neu_ready(N, L.t_q, L.t_z, L.t_o) && (((uintptr_t) L.wq | (uintptr_t) L.wz | (uintptr_t) L.wo) & 15) == 0;
    }
    if (K::mid_chain_neu_stufe() > 0)
        std::fprintf(stderr, "fle-basalt: GDN middle: %s (FLE_BASALT_MID_KERN)\n",
                     !s.mid_neu ? "the older kernel, the projection types are not Q8_0 or int8 rows" : K::mid_chain_neu_stufe() == 1 ? "Basalt v0.11.0's kernel" : "pull request #4057's kernel");
    // FLE_BASALT_DENSE_FP4: all GDN layers or none (one chain, one set of counters)
    {
        bool da = false, alle = s.mid_neu;
        for (const Layer& L : W.layers) {
            if (L.qsa) continue;
            da = da || L.fq != nullptr;
            alle = alle && L.fq != nullptr && L.fz != nullptr && L.fo != nullptr && K::mid_chain_neu_ready(N, K::kFleFp4Row, K::kFleFp4Row, K::kFleFp4Row);
        }
        s.mid_fp4 = da && alle;
        if (da)
            std::fprintf(stderr, "fle-basalt: decode windows: the GDN projections %s (FLE_BASALT_DENSE_FP4)\n",
                         s.mid_fp4 ? "as NVFP4 rows" : "stay as they are: the NVFP4 rows need FLE_BASALT_MID_KERN=2 and Q8_0 or int8-row projections beside them");
    }
    s.explicit_apply = std::getenv("FLE_BASALT_EXPLICIT") != nullptr && std::strcmp(std::getenv("FLE_BASALT_EXPLICIT"), "0") != 0;

    K::QsaShapes& Sh = s.S;
    Sh.n_head = NH; Sh.n_head_kv = NKV; Sh.head_dim = HD; Sh.n_rot = 64; Sh.idx_n_head = IQ; Sh.idx_dim = ID; Sh.idx_block = 4; Sh.idx_top_k = 2048; Sh.page_size = 4;
    int lo_prio = 0, hi_prio = 0;
    CK(cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio));
    // FLE_BASALT_PRIO=<n> (default 1, 0 = as before): the main stream n levels below the side streams, so that their small kernels (the shared expert, the indexer's posts and
    // selection) get the first free SMs instead of queueing behind the main stream's wide grids.  Lower numbers are higher priorities; running kernels are not preempted
    // (NVIDIA, CUDA Runtime API, cudaStreamCreateWithPriority).  The graphs take each node's priority from its stream (cudaGraphInstantiateFlagUseNodePriority).
    const int cs_prio = std::min(lo_prio, hi_prio + std::max(0, K::fle_schalter("FLE_BASALT_PRIO", 1)));
    CK(cudaStreamCreateWithPriority(&s.cs, cudaStreamNonBlocking, cs_prio));
    if (cs_prio != hi_prio) std::fprintf(stderr, "fle-basalt: main stream at priority %d, side streams at %d (FLE_BASALT_PRIO)\n", cs_prio, hi_prio);
    for (auto& q : s.qs) CK(cudaStreamCreateWithPriority(&q, cudaStreamNonBlocking, hi_prio));
    CK(cudaStreamCreateWithPriority(&s.side, cudaStreamNonBlocking, hi_prio));
    {
        int p = lo_prio;
        CK(cudaStreamGetPriority(s.cs, &p));
        for (auto& q : s.ple_s) CK(cudaStreamCreateWithPriority(&q, cudaStreamNonBlocking, p));
        for (auto& e : s.ev_ple) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&s.ev_zellen, cudaEventDisableTiming));
    }
    for (auto& e : s.qev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&s.ev_pair, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&s.ev_join, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&s.ev_rg, cudaEventDisableTiming));
    CK(cudaStreamCreateWithPriority(&s.s_vor, cudaStreamNonBlocking, hi_prio));
    CK(cudaEventCreateWithFlags(&s.ev_vor, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&s.ev_vor_da, cudaEventDisableTiming));
    CK(cudaEventCreate(&s.ev_t0));
    CK(cudaEventCreate(&s.ev_t1));
    // V2w: the commit stream at the lowest priority (the draft's kernels on cs win the SMs; the commit's 32 grid-stride blocks fill what is left)
    s.commit_neben = std::getenv("FLE_BASALT_COMMIT_NEBEN") != nullptr && std::strcmp(std::getenv("FLE_BASALT_COMMIT_NEBEN"), "0") != 0;
    if (s.commit_neben) {
        CK(cudaStreamCreateWithPriority(&s.cm, cudaStreamNonBlocking, lo_prio));
        CK(cudaEventCreateWithFlags(&s.ev_cfork, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&s.ev_cjoin, cudaEventDisableTiming));
        std::fprintf(stderr, "fle-basalt: V2w commit beside the draft on (FLE_BASALT_COMMIT_NEBEN): window commits run on their own stream (priority %d)\n", lo_prio);
    }
    s.pdl = std::getenv("FLE_BASALT_PDL") != nullptr && std::strcmp(std::getenv("FLE_BASALT_PDL"), "0") != 0;
    if (s.pdl) std::fprintf(stderr, "fle-basalt: V2w chain with programmatic dependent launch on (FLE_BASALT_PDL): hc reads, mid chains (ordinals), routers as in Basalt's verify window\n");

    s.max_cells = ((ctx->n_cells + 7) / 4) * 4 + 8;
    s.n_pages = s.max_cells / 4;
    s.max_blocks = s.max_cells / Sh.idx_block + 2;
    s.cap = K::qsa_selection_width(K::kTopkMaxCells, Sh);

    s.R = dalloc_zero<float>(D * MT); s.inj = dalloc_zero<float>(HC * MT); s.inj2 = dalloc_zero<float>(HC * MT); s.inj3 = dalloc_zero<float>(HC * MT);
    s.mixed = dalloc_zero<float>(N * MT); s.mixed2 = dalloc_zero<float>(N * MT); s.mixed3 = dalloc_zero<float>(N * MT);
    s.lo = dalloc_zero<float>(LR * MT); s.rs = dalloc_zero<float>(HC * MT); s.xn = dalloc_zero<float>(D * MT); s.bo = dalloc_zero<float>(N * MT);
    s.xq = dalloc_zero<uint8_t>((size_t) (4096 / 32) * 36 * MT + 4096);
    s.z = dalloc_zero<float>(ZV * MT);
    s.logits = dalloc_zero<float>(NE * MT); s.sh_g = dalloc_zero<float>(MT); s.wts = dalloc_zero<float>(KT * MT); s.ids = dalloc_zero<int32_t>(KT * MT);
    s.capx = 8 * KT;
    s.ptr_off = ((4 + (s.capx + 1) + 2 * s.capx) + 1) & ~1ll;
    s.plan = dalloc_zero<int32_t>((size_t) (s.ptr_off + 4 * s.capx + (s.capx + 1) + 1) + 16);
    s.plan_err = dalloc_zero<uint32_t>(16);
    s.parts = dalloc_zero<float>((size_t) KT * N * MT); s.shared = dalloc_zero<float>(N * MT); s.moe_out = dalloc_zero<float>(N * MT);
    s.sh_gate = dalloc_zero<float>(512 * MT); s.sh_up = dalloc_zero<float>(512 * MT);
    s.nat_xq = dalloc_zero<uint8_t>((size_t) N * 2 * MT);   // the experts' activation rows: q8_1 (36 bytes per 32 values) or, NVFP4 tiles, f16
    size_t sc = 0;
    for (const Layer& L : W.layers) sc = std::max(sc, (size_t) K::native_expert_scratch_bytes(L.experts.L, KT * MT));
    s.scratch = dalloc_zero<uint8_t>(sc);
    s.qfull = dalloc_zero<float>((size_t) NH * 2 * HD * MT); s.qcur = dalloc_zero<float>((size_t) NH * HD * MT);
    s.kcur = dalloc_zero<float>((size_t) NKV * HD * MT); s.vcur = dalloc_zero<float>((size_t) NKV * HD * MT);
    s.qidx = dalloc_zero<float>((size_t) IQ * ID * MT);
    s.scores = dalloc_zero<float>((size_t) MT * s.max_blocks);
    s.sel = dalloc_zero<int32_t>((size_t) MT * s.cap);
    s.attn_scratch = dalloc_zero<float>((size_t) MT * K::qsa_decode_attn_scratch_floats(s.cap, Sh));
    s.attn = dalloc_zero<float>((size_t) NH * HD * MT); s.attn32 = dalloc_zero<float>((size_t) NH * HD * MT);
    s.step = dalloc_zero<int32_t>(MT * K::kStepCount);
    s.pos = dalloc_zero<int32_t>((size_t) MT * (NH + NKV + IQ));
    s.emb = dalloc_zero<float>(N * MT);
    s.ple_emb = dalloc_zero<float>(N * MT); s.ple_hist = dalloc_zero<float>(PLE_HIST_FLOATS); s.ple_key = dalloc_zero<float>(D * MT); s.ple_value = dalloc_zero<float>(N * MT);
    s.ple_snap = dalloc_zero<float>((size_t) PLE_HIST_FLOATS * MT); s.ple_win = dalloc_zero<float>((size_t) 2 * MT * D);
    s.ple_gate = dalloc_zero<float>(HC); s.ple_gated = dalloc_zero<float>(D); s.ple_norm = dalloc_zero<float>(D); s.ple_conv = dalloc_zero<float>(D);
    s.ple_scratch = dalloc_zero<uint8_t>(K::ple_block_scratch_bytes() + (size_t) K::native_q8_1_bytes(N, MT) + 4096);
    s.zero = dalloc_zero<float>(N * MT); s.head_mixed = dalloc_zero<float>(N * MT); s.head_logits = dalloc_zero<float>((size_t) VOCAB * MT);
    // GDN window buffers (T = 1 in place; shared by all layers) and the indexer window rows
    s.qkv = dalloc_zero<float>((size_t) MT * C); s.hh = dalloc_zero<float>((size_t) MT * C);
    s.gate = dalloc_zero<float>((size_t) MT * HV); s.beta = dalloc_zero<float>((size_t) MT * HV);
    s.idx_raw = dalloc_zero<float>((size_t) ID * MT); s.tail_snap = dalloc_zero<float>(3 * ID);
    s.raw32 = dalloc_zero<float>((size_t) s.max_cells * ID);
    s.hs.assign((size_t) MT * K::kStepCount, 0);
    s.hp.assign((size_t) MT * (NH + NKV + IQ), 0);

    int n_gdn = 0, n_qsa = 0;
    for (int il = 0; il < NL; ++il) {
        s.gi[il] = W.layers[il].qsa ? -1 : n_gdn++;
        s.qi[il] = W.layers[il].qsa ? n_qsa++ : -1;
    }
    s.gdn = dalloc_zero<float>(GDN_FLOATS * std::max(n_gdn, 1));
    std::vector<int32_t> pt((size_t) s.n_pages);
    for (size_t i = 0; i < pt.size(); ++i) pt[i] = (int32_t) i;
    for (int il = 0; il < NL; ++il) {
        if (!W.layers[il].qsa) continue;
        Qst& st = s.q[il];
        if (!s.fq8) {   // S5: with FLE's q8_0 cache the arena holds no K/V
            st.k_q = dalloc_zero<int8_t>((size_t) s.max_cells * NKV * HD); st.v_q = dalloc_zero<int8_t>((size_t) s.max_cells * NKV * HD);
            st.k_scale = dalloc_zero<uint16_t>((size_t) s.max_cells * NKV * 4); st.v_scale = dalloc_zero<uint16_t>((size_t) s.max_cells * NKV * 4);
            st.page_table = dalloc_zero<int32_t>(s.n_pages);
            CK(cudaMemcpy(st.page_table, pt.data(), pt.size() * 4, cudaMemcpyHostToDevice));
        }
        st.idx_tail = dalloc_zero<float>(3 * ID); st.idx_dead = dalloc_zero<float>(ID);
        st.idx_pooled = dalloc_zero<float>((size_t) (s.max_cells / 4 + 2) * ID); st.idx_block_pos = dalloc_zero<int32_t>(4);
        st.w_raw = dalloc_zero<float>((size_t) ID * MT); st.w_snap = dalloc_zero<float>(3 * ID);
    }
    // S4: window buffers per GDN layer (the commit replays them), commit arguments
    s.n_gdn = n_gdn; s.n_qsa = n_qsa;
    s.wg_qkv = dalloc_zero<float>((size_t) MT * C * std::max(n_gdn, 1)); s.wg_hh = dalloc_zero<float>((size_t) MT * C * std::max(n_gdn, 1));
    s.wg_gate = dalloc_zero<float>((size_t) MT * HV * std::max(n_gdn, 1)); s.wg_beta = dalloc_zero<float>((size_t) MT * HV * std::max(n_gdn, 1));
    s.d_nkeep = dalloc_zero<int32_t>(4); s.d_cpos = dalloc_zero<int32_t>(MT);
    s.ple_hist0 = dalloc_zero<float>(PLE_HIST_FLOATS);
    s.d_pos0 = dalloc_zero<int32_t>(4);
    s.route_done = dalloc_zero<uint32_t>(4);   // zeroed before any stream reads it: this function ends with a device synchronize
    s.h_pos0.assign(4, 0);
    s.use_graph = std::getenv("FLE_BASALT_GRAPH") == nullptr || std::strcmp(std::getenv("FLE_BASALT_GRAPH"), "0") != 0;
    s.hcp.assign(MT, -1); s.hnk.assign(1, 0);
    {
        K::GdnCommitLayers& g = s.cga;
        g.state = s.gdn; g.h = s.wg_hh; g.qkv = s.wg_qkv; g.gate = s.wg_gate; g.beta = s.wg_beta;
        g.state_stride = GDN_FLOATS; g.h_stride = (size_t) MT * C; g.gb_stride = (size_t) MT * HV;
        g.C = C; g.h_k = HK; g.h_v = HV; g.n_layers = n_gdn; g.n_keep = s.d_nkeep;
        K::QsaCommitLayers& a = s.cqa;
        a.pos = s.d_cpos; a.rope_pos = nullptr; a.rope_stride = 0; a.epsilon = EPS; a.n_tok = 0; a.n_layers = n_qsa;
        for (int il = 0; il < NL; ++il) {
            if (!W.layers[il].qsa) continue;
            const Qst& st = s.q[il];
            K::QsaCommitLayer& q = a.layer[s.qi[il]];
            q.raw = st.w_raw; q.tail_snap = st.w_snap; q.gamma = W.layers[il].ik_norm;
            q.tail = st.idx_tail; q.dead = st.idx_dead; q.pooled = st.idx_pooled; q.block_pos = st.idx_block_pos;
            q.max_cells = (int) s.max_cells; q.pooled_stride = ID;
        }
    }
    CK(cudaDeviceSynchronize());
    return up.release();
}

// ---------------------------------------------------------------------------------------------------------------- the step (T = 1), after m2_full.cpp
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s) {
    const int mask = K::dense_tc_mask() | (n_in == 2048 ? 2 | 32 : 0);
    if ((mask & bit) && K::dense_tc_supported(type, n_in, n_out, w) && K::dense_tc_type_on(type)) K::dense_tc(type, w, xq, y, n_in, n_out, n, s);
    else K::native_mmvq(type, w, xq, y, n_in, n_out, n, s);
}

void apply_pending(Shadow& c, const HcHalf& W) {
    K::HcFusedArgs h;
    h.n_embd = N; h.T = c.T; h.R = c.R; h.R_out = c.R; h.apply = true; h.bo_prev = c.moe_out; h.inj_prev = c.inj2;
    h.w_norm = W.norm;
    h.w_down = (const uint16_t*) W.down.key; h.w_up = (const uint16_t*) W.up.key; h.w_inject = (const uint16_t*) W.inject.key;
    h.eps = EPS; h.lo = c.lo; h.rs = c.rs; h.inject_out = c.inj3; h.mixed = c.mixed3; h.xn = c.xn;
    K::hc_fused_read(h, c.cs);
}

// Weights into the L2 for later kernels (FLE_BASALT_QSA_VORAB): up to eight ranges in pieces of 64 KiB, one a thread.  Reads no buffer a kernel writes and writes nothing.
struct VorK {
    const char* p[8];
    unsigned n[8];   // bytes, multiples of 16
    int m;
};
__global__ void __launch_bounds__(32) vor_kernel(const VorK a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    unsigned i = blockIdx.x * 32 + threadIdx.x;
    for (int r = 0; r < a.m; ++r) {
        const unsigned st = (a.n[r] + 65535) / 65536;
        if (i < st) {
            const unsigned rest = a.n[r] - i * 65536, sz = rest < 65536 ? rest : 65536;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a.p[r] + (size_t) i * 65536), "r"(sz) : "memory");
            return;
        }
        i -= st;
    }
#endif
}

// FLE_BASALT_QSA_VORAB (bits, default 0): in an attention layer, after the query projection, when the selection and the attention leave the card's memory nearly idle, these weights
// come into the L2: 1 = its output projection, 2 = the following FFN block's hyper-connection matrices (with FLE_BASALT_HC_FP8=1), 4 = that block's router and shared expert (int8 rows).
// 16.8 MB in all with int8 rows.  Weights only: no result changes.
int qsa_vorab() {
    static const int teile = K::fle_schalter("FLE_BASALT_QSA_VORAB", 0);
    return teile;
}
void vorab_qsa(Shadow& c, const Layer& L) {
    VorK a{};
    auto dazu = [&](const void* p, size_t n) {
        if (p == nullptr || a.m >= 8 || ((uintptr_t) p & 15) != 0) return;
        a.p[a.m] = (const char*) p;
        a.n[a.m++] = (unsigned) (n & ~(size_t) 15);
    };
    if (qsa_vorab() & 1) {
        if (L.fo != nullptr) dazu(L.fo, K::fp4_rows_bytes(N, NH * HD));
        else if (L.t_o == K::kNativeI8Row) dazu(L.wo, (size_t) N * NH * HD + (size_t) N * 4);
    }
    if ((qsa_vorab() & 2) && c.W->hc_f8.size() > (size_t) L.il * 2 + 1) {
        const HcF8& f = c.W->hc_f8[(size_t) L.il * 2 + 1];
        dazu(f.dq, (size_t) LR * D + LR * 2);
        dazu(f.uq, (size_t) LR * D + D * 2);
    }
    if (qsa_vorab() & 4) {
        dazu(L.router, (size_t) NE * N * 2);
        const size_t halb = (size_t) kFf * N;
        if (L.shexp.gate_type == K::kNativeI8Row) dazu(L.shexp.gate_data, halb + kFf * 4);
        if (L.shexp.up_type == K::kNativeI8Row) dazu(L.shexp.up_data, halb + kFf * 4);
        if (L.shexp.down_type == K::kNativeI8Row) dazu(L.shexp.down_data, halb + N * 4);
    }
    if (a.m == 0) return;
    unsigned st = 0;
    for (int r = 0; r < a.m; ++r) st += (a.n[r] + 65535) / 65536;
    CK(cudaEventRecord(c.ev_vor, c.cs));
    CK(cudaStreamWaitEvent(c.s_vor, c.ev_vor, 0));
    vor_kernel<<<(st + 31) / 32, 32, 0, c.s_vor>>>(a);
    CK(cudaGetLastError());
    CK(cudaEventRecord(c.ev_vor_da, c.s_vor));
    c.vor_offen = true;
}

void gdn_mid(Shadow& c, const Layer& L, int il) {
    const int T = c.T;
    K::MidChainArgs ma;
    ma.T = T; ma.xq = c.xq; ma.wq = L.wq; ma.wz = L.wz; ma.wo = L.wo;
    ma.type_q = L.t_q; ma.type_z = L.t_z; ma.type_o = L.t_o;   // P3: FLE's types (checked against the mid chain's at build time)
    static const bool takt = K::fle_schalter("FLE_BASALT_TAKT_DICHT", 0) != 0;
    const Layer& Lw = takt && !c.W->layers[0].qsa ? c.W->layers[0] : L;   // FLE_BASALT_TAKT_DICHT=1 (TIMING ONLY, wrong text): eight weight tiles of layer 0 stand for every layer's
    if (takt) {
        ma.wq = Lw.wq; ma.wz = Lw.wz; ma.wo = Lw.wo; ma.takt = 7;
        static bool gesagt = false;
        if (!gesagt) std::fprintf(stderr, "fle-basalt: FLE_BASALT_TAKT_DICHT=1: TIMING ONLY, the GDN projections are read from eight tiles of layer 0, the text is WRONG\n");
        gesagt = true;
    }
    if (c.mid_fp4) {   // FLE_BASALT_DENSE_FP4
        ma.wq = Lw.fq; ma.wz = Lw.fz; ma.wo = Lw.fo;
        ma.type_q = ma.type_z = ma.type_o = K::kFleFp4Row;
        ma.scale_q = Lw.fsq; ma.scale_z = Lw.fsz; ma.scale_o = Lw.fso;
    }
    K::DecRecArgs& ra = ma.rec;
    // T = 1: in place (state and conv history are written by the step).  T > 1: a window with its own rows per layer, the commit replays them over the first n_keep rows
    ra.state = c.gdn + GDN_FLOATS * c.gi[il]; ra.qkv = T > 1 ? c.wg_qkv + (size_t) MT * C * c.gi[il] : c.qkv; ra.conv_w = L.conv_w; ra.x = c.mixed;
    ra.w_alpha = L.w_alpha; ra.w_beta = L.w_beta; ra.dt = L.dt; ra.ssm_a = L.ssm_a; ra.z = c.z; ra.gamma = L.gamma;
    ra.h = T > 1 ? c.wg_hh + (size_t) MT * C * c.gi[il] : c.hh;
    ra.gate = T > 1 ? c.wg_gate + (size_t) MT * HV * c.gi[il] : c.gate;
    ra.beta = T > 1 ? c.wg_beta + (size_t) MT * HV * c.gi[il] : c.beta;
    ra.yq = c.xq;
    ra.C = C; ra.n_embd = N; ra.h_k = HK; ra.h_v = HV; ra.eps = EPS; ra.gate_act = K::GdnGate::Sigmoid;
    ma.bo = c.bo; ma.out = c.mid_fp4 || K::mid_chain_out_exact(L.t_o, L.wo, ZV, N); ma.in_place = (T == 1); ma.ord = 0;
    // FLE_BASALT_MID_FLAGS=1 (default 0): a recurrence head starts when its own qkv rows are there instead of the whole projection (Basalt's --exp mid_rec_flags, off there too).  Same bits.
    static const bool flaggen = K::fle_schalter("FLE_BASALT_MID_FLAGS", 0) != 0;
    ma.rec_flags = flaggen;
    {
        // V2w (FLE_BASALT_PDL): Basalt's record_layer: the ordinal within the chain (0 zeroes the counters with a memset, so its launch is plain), later ones are programmatic
        // dependents of the hc read in front of them
        if (c.pdl_run) ma.ord = c.mid_ord++;
        K::PdlScope ps(c.pdl_run, ma.ord == 0);
        if (c.mid_neu && K::mid_chain_neu_supported(ma)) K::mid_chain_neu(ma, c.cs);
        else if (!c.mid_neu) K::mid_chain(ma, c.cs);
        else throw std::runtime_error("the newer GDN middle kernel refused its arguments (FLE_BASALT_MID_KERN=0 takes the older one)");
    }
    if (!ma.out) {
        K::PdlScope po(false);   // V2w: a plain launch (the chain needs every SM until it ends)
        if (K::dense_tc_supported(L.t_o, ZV, N, L.wo)) K::dense_tc(L.t_o, L.wo, c.xq, c.bo, ZV, N, T, c.cs);
        else K::native_mmvq(L.t_o, L.wo, c.xq, c.bo, ZV, N, T, c.cs);
    }
}

// V2: the cells a QSA layer reads and (double write) writes: FLE's cache rows of that layer.  For the 40 layers they come from the last hand-over (c.fc); the MTP
// draft layer (V2) passes the draft context's rows.
struct QsaCells {
    const void *k = nullptr, *v = nullptr, *idx = nullptr;
    long long kv_row_bytes = 0, idx_row_bytes = 0;
    bool fq8 = false;
    int rot = 0;
    // V2c: the indexer raw keys and the tail snapshot go here instead of the defaults (T > 1: the layer's w_raw / w_snap, T = 1: the shared scratch); kv_only: only K/V and
    // the indexer (no query, no selection, no attention, no output projection: the draft's catch-up rows, whose outputs nobody reads)
    float* raw = nullptr;
    float* snap = nullptr;
    bool kv_only = false;
    bool vorab = false;   // a window's layer with FLE_BASALT_QSA_VORAB
};

// FLE_BASALT_QSA_FENSTER (bits, default 7; 0 = as before): 1 = the indexer cells of a window's rows go to FLE's cache in one launch on the selection's stream, beside the attention;
// 2 = with FLE_BASALT_PDL=1 the kernels of a branch that follow a kernel of the chain are programmatic dependents, as in Basalt's record_qsa (a branch's first launch after a wait is plain);
// 4 = the K and V projections (int8 rows) in one launch (pull request #4057), so the K/V post kernel does not wait for the indexer query's branch
int qsa_fenster() {
    static const int teile = K::fle_schalter("FLE_BASALT_QSA_FENSTER", 7);
    return teile;
}
void qsa_mid_x(Shadow& c, const Layer& QA, const Qst& st, const QsaCells& cl, bool dbl);

void qsa_mid(Shadow& c, const Layer& QA, int il) {
    QsaCells cl;
    cl.k = c.fc.k[il]; cl.v = c.fc.v[il]; cl.idx = c.fc.idx[il]; cl.kv_row_bytes = c.fc.kv_row_bytes; cl.idx_row_bytes = c.fc.idx_row_bytes; cl.fq8 = c.fq8; cl.rot = c.rot;
    cl.vorab = qsa_vorab() != 0;
    qsa_mid_x(c, QA, c.q[il], cl, c.dbl);
}

void qsa_mid_x(Shadow& c, const Layer& QA, const Qst& st, const QsaCells& cl, bool dbl) {
    const int T = c.T;
    const K::QsaShapes& S = c.S;
    const K::RopeScaling& rs_ = K::rope_scaling();
    cudaStream_t cs = c.cs;
    float* const raw = cl.raw ? cl.raw : T > 1 ? st.w_raw : c.idx_raw;           // the indexer's raw keys of the window rows (the commit re-appends the kept ones)
    float* const snap = cl.snap ? cl.snap : T > 1 ? st.w_snap : c.tail_snap;
    const bool full = !cl.kv_only;
    const bool q_pdl = c.pdl_run && (qsa_fenster() & 2) != 0;
    const bool zellen_neben = dbl && cl.fq8 && (qsa_fenster() & 1) != 0;
    const bool kv_paar = (qsa_fenster() & 4) != 0 && QA.t_k == K::kNativeI8Row && QA.t_v == K::kNativeI8Row && (K::dense_tc_mask() & 32) != 0 &&
                         K::dense_sk_supported(N, T, NKV * HD, NKV * HD, QA.wk, QA.wv, c.xq);
    CK(cudaEventRecord(c.qev[0], cs));
    for (cudaStream_t q : c.qs) CK(cudaStreamWaitEvent(q, c.qev[0], 0));
    if (full) {
        K::PdlScope p1(q_pdl, true);
        K::bf16_gemv_fp32_mmvf_multi(c.mixed, N, QA.iq_proj, c.qidx, IQ * ID, N, IQ * ID, T, c.qs[1]);
        K::QsaDecQPost qi;
        qi.q_full = c.qfull; qi.qcur = c.qcur; qi.pos_q = c.pos; qi.q_norm = QA.q_norm; qi.q_idx = c.qidx;
        qi.pos_i = c.pos + MT * (NH + NKV); qi.idx_q_norm = QA.iq_norm; qi.eps = EPS; qi.rot = false; qi.part = 2;
        K::qsa_dec_q_post(qi, T, S, rs_, c.qs[1]);
    }
    CK(cudaEventRecord(c.qev[4], c.qs[1]));
    if (!kv_paar) {
        K::PdlScope pv(q_pdl, !full);   // after the indexer query's post kernel (without it: after the wait, plain)
        if (QA.t_v == kBF16) K::bf16_gemv_fp32_mmvf_multi(c.mixed, N, (const uint16_t*) QA.wv, c.vcur, NKV * HD, N, NKV * HD, T, c.qs[1]);   // P3: as the indexer
        else dense_proj(32, QA.t_v, QA.wv, c.xq, c.vcur, N, NKV * HD, T, c.qs[1]);
    }
    CK(cudaEventRecord(c.qev[1], c.qs[1]));
    auto kv_args = [&]() {
        K::QsaDecKvPost kp;
        kp.kcur = c.kcur; kp.vcur = c.vcur; kp.pos_k = c.pos + MT * NH; kp.k_norm = QA.k_norm; kp.steps = c.step;
        if (cl.fq8) {   // S5: K/V straight into FLE's q8_0 rows (rows FLE left pending are skipped: d_pos0[1])
            kp.k_fq8 = (uint8_t*) cl.k; kp.v_fq8 = (uint8_t*) cl.v; kp.fq8_row_bytes = cl.kv_row_bytes; kp.fq8_skip = c.d_pos0 + 1; kp.fq8_rot = cl.rot;
        } else {
            kp.k_q = st.k_q; kp.v_q = st.v_q; kp.k_scale = st.k_scale; kp.v_scale = st.v_scale; kp.page_table = st.page_table;
        }
        kp.idx_raw = raw; kp.idx_k_norm = QA.ik_norm;
        kp.tail = st.idx_tail; kp.dead = st.idx_dead; kp.pooled = st.idx_pooled; kp.pooled_stride = ID;
        kp.block_pos = st.idx_block_pos; kp.tail_snap = snap;
        kp.max_cells = (int) c.max_cells; kp.eps = EPS;
        return kp;
    };
    K::bf16_gemv_fp32_mmvf_multi(c.mixed, N, QA.ik_proj, raw, ID, N, ID, T, c.qs[2]);
    {
        K::QsaDecKvPost ia = kv_args();
        ia.part = 2;
        K::qsa_dec_kv_post(ia, T, S, rs_, c.qs[2]);
    }
    CK(cudaStreamWaitEvent(c.qs[2], c.qev[4], 0));
    if (full) {
        K::PdlScope pw(q_pdl);   // the scores after the indexer's post kernel, the top-k after the scores
        K::qsa_block_scores(st.idx_pooled, (int64_t) ID, st.idx_dead, c.qidx, c.step, T, c.max_blocks, S, c.scores, c.qs[2], -1, true);
        K::qsa_block_topk(c.scores, c.step, T, c.max_blocks, c.cap, S, c.sel, c.qs[2]);
    }
    CK(cudaEventRecord(c.qev[2], c.qs[2]));
    if (zellen_neben) {   // the attention waits for the selection only; the layer's end waits for the cells (ev_zellen), so no window ends before they are written
        fle_basalt_q8::idx_cells_write_q8_dev(raw, st.idx_pooled, (void*) cl.idx, cl.idx_row_bytes, c.d_pos0, T, c.qs[2]);
        CK(cudaGetLastError());
        CK(cudaEventRecord(c.ev_zellen, c.qs[2]));
    }
    if (kv_paar) K::dense_sk(QA.wk, c.kcur, NKV * HD, QA.wv, c.vcur, NKV * HD, c.xq, N, T, c.qs[0]);   // both in one launch, a row's bits as in its own
    else if (QA.t_k == kBF16) K::bf16_gemv_fp32_mmvf_multi(c.mixed, N, (const uint16_t*) QA.wk, c.kcur, NKV * HD, N, NKV * HD, T, c.qs[0]);   // P3: as the indexer
    else dense_proj(32, QA.t_k, QA.wk, c.xq, c.kcur, N, NKV * HD, T, c.qs[0]);
    if (!kv_paar) CK(cudaStreamWaitEvent(c.qs[0], c.qev[1], 0));
    {
        K::QsaDecKvPost ka = kv_args();
        ka.part = 1;
        K::qsa_dec_kv_post(ka, T, S, rs_, c.qs[0]);
    }
    CK(cudaEventRecord(c.qev[3], c.qs[0]));
    if (full) {
        {
            K::PdlScope pq(q_pdl);   // after the hc read's last kernel (the fork above adds none on this stream)
            if (QA.fq != nullptr && K::fp4_dense_supported(N, NH * 2 * HD, T, QA.fq)) K::fp4_dense(QA.fq, QA.fsq, c.xq, c.qfull, N, NH * 2 * HD, T, cs);
            else dense_proj(8, QA.t_q, QA.wq, c.xq, c.qfull, N, NH * 2 * HD, T, cs);
        }
        if (cl.vorab) vorab_qsa(c, QA);
        K::QsaDecQPost qp;
        qp.q_full = c.qfull; qp.qcur = c.qcur; qp.pos_q = c.pos; qp.q_norm = QA.q_norm; qp.q_idx = c.qidx;
        qp.pos_i = c.pos + MT * (NH + NKV); qp.idx_q_norm = QA.iq_norm; qp.eps = EPS; qp.rot = (cl.rot & 1) != 0; qp.part = 1;   // S5: the query rotated like FLE's K cells
        K::qsa_dec_q_post(qp, T, S, rs_, cs);
    }
    CK(cudaStreamWaitEvent(cs, c.qev[3], 0));
    CK(cudaStreamWaitEvent(cs, c.qev[2], 0));
    if (dbl) {   // S2b: FLE's cells at the cell index = position get this token's f16 K/V, raw indexer key and (block closes) pooled key (S4: every row of the window).  The position is read
                 // from the device word d_pos0, so the chain can be captured in a CUDA graph (only FLE's cache base pointers are baked in)
        for (int t = 0; t < T; ++t) {
            if (cl.fq8) {   // S5: K/V are already in FLE's q8_0 rows (kv_post); the indexer row as q8_0
                if (!zellen_neben) fle_basalt_q8::idx_cell_write_q8(raw + (size_t) t * ID, st.idx_pooled, (void*) cl.idx, cl.idx_row_bytes, c.d_pos0, t, cs);
                continue;
            }
            kv_cell_write_dev_kernel<<<2, 256, 0, cs>>>(c.kcur + (size_t) t * NKV * HD, c.vcur + (size_t) t * NKV * HD, (char*) cl.k, (char*) cl.v, cl.kv_row_bytes, c.d_pos0, t);
            idx_cell_write_dev_kernel<<<1, ID, 0, cs>>>(raw + (size_t) t * ID, st.idx_pooled, (char*) cl.idx, cl.idx_row_bytes, c.d_pos0, t);
        }
        CK(cudaGetLastError());
    }
    if (!full) {
        if (zellen_neben) CK(cudaStreamWaitEvent(cs, c.ev_zellen, 0));
        return;
    }
    K::PdlScope pa(q_pdl);   // the chunks after the query's post kernel (and the joined branches), the merge after them, the output projection after the merge
    {
        K::QsaAttnPools pools;
        if (cl.fq8) {   // S5: FLE's q8_0 rows (cell = position)
            pools.k_fq8 = (const uint8_t*) cl.k; pools.v_fq8 = (const uint8_t*) cl.v; pools.fq8_row_bytes = cl.kv_row_bytes; pools.fq8_vrot = (cl.rot & 2) != 0;
        }
        pools.page_table = st.page_table;
        pools.k_q = st.k_q; pools.v_q = st.v_q; pools.k_scale = st.k_scale; pools.v_scale = st.v_scale;
        K::qsa_dec_attn(c.qcur, pools, c.sel, c.step, c.cap, S, c.attn_scratch, c.attn, T, cs, c.qfull, c.attn32, c.xq, nullptr);
    }
    if (QA.fo != nullptr && K::fp4_dense_supported(NH * HD, N, T, QA.fo)) K::fp4_dense(QA.fo, QA.fso, c.xq, c.bo, NH * HD, N, T, cs);
    else dense_proj(16, QA.t_o, QA.wo, c.xq, c.bo, NH * HD, N, T, cs);
    if (zellen_neben) CK(cudaStreamWaitEvent(cs, c.ev_zellen, 0));
}

// Marble MoE (FLE_BASALT_MOE_CACHE=1, 14.12.2026): a layer whose experts live in FLE's MoE cache.  The router's ids are planned in two
// steps: moe_stage_kernel gives each selected expert that has no slot (res[e] < 0) a slot of the group (CLOCK with second chance over the
// group's slots; slots the layer reads stay), records it in the device mirror (res, own) and in the log for FLE's LRU; moe_stage_copy_kernel
// copies those experts from the page-locked host tensors into their slots (the device reads host memory over the bus); resident_plan then
// plans every entry as a hit.  The expert kernels read the same bytes as from a fully resident layer: the rows are those of Basalt with all
// experts in VRAM (lossless), whichever slots they came from.
struct MoeStageK {
    int32_t* res;        // the layer's row of res_all
    int32_t* res_all;
    int32_t* own;
    uint8_t* ref;
    uint32_t* hand;
    int32_t* copy_list;
    int32_t* dlog;
    uint32_t* dlog_n;
    uint32_t log_cap;
    int own_off, n_slots, grp, il;
    // V5c, Basalt side (LOSSY): box == nullptr = off
    uint8_t* box;
    int32_t* res_plan;
    uint32_t* hyb_ctr;
    int32_t* hyb_ent;
    const float* mixed;
    int T, max_rows, max_ent;
};

__global__ void __launch_bounds__(256) moe_stage_kernel(const int32_t* __restrict__ ids, int n, MoeStageK a) {
    __shared__ int s_sel[256];
    __shared__ int s_n;
    __shared__ int s_nc;
    __shared__ uint8_t s_cpu[256];
    const int e = threadIdx.x;
    s_sel[e] = 0;
    if (e == 0) {
        s_n = 0;
        s_nc = 0;
    }
    __syncthreads();
    for (int j = e; j < n; j += blockDim.x) {
        const int x = ids[j];
        if (x >= 0 && x < 256) atomicAdd(&s_sel[x], 1);   // V5c: rows per expert (the staging only asks != 0)
    }
    __syncthreads();
    const bool sel = s_sel[e] != 0;
    const int r = sel ? a.res[e] : -1;
    // V5c (LOSSY): a miss of at most max_rows rows (0 = any) is computed by FLE's CPU pool instead of being staged
    const bool cpu = a.box != nullptr && sel && r < 0 && (a.max_rows == 0 || s_sel[e] <= a.max_rows);
    if (sel && r >= 0) a.ref[a.own_off + r] = 1;   // a hit: second chance for its slot
    __syncthreads();
    if (sel && r < 0 && !cpu) {
        const int key = a.il * 256 + e;
        int got = -1;
        for (int t = 0; t < 4 * a.n_slots && got < 0; ++t) {
            const int s = (int) (atomicAdd(&a.hand[a.grp], 1u) % (unsigned) a.n_slots);
            volatile uint8_t* rf = a.ref + a.own_off + s;
            if (*rf) {
                *rf = 0;
                continue;
            }
            const int old = ((volatile int32_t*) a.own)[a.own_off + s];
            if (old >= 0 && old / 256 == a.il && s_sel[old % 256]) continue;   // this layer reads it
            if (atomicCAS(&a.own[a.own_off + s], old, key) != old) continue;
            got = s;
            if (old >= 0) a.res_all[old] = -1;   // its expert (an earlier layer of this window, or one not selected now) is a miss from now on
        }
        // 15.12.2026: a linear pass when the CLOCK found nothing.  The hand is shared by all miss threads (atomicAdd), so one thread sees
        // only every k-th slot; with a small group (65 slots for up to 64 selected experts) its 4 x n_slots tries can all land on protected
        // slots.  This pass ignores the second chance: it takes the first slot that no selected expert of this layer owns.  A slot it skips
        // or loses (CAS) stays protected until the window ends, so finding none means all n_slots are protected by at most 63 others:
        // impossible with n_slots >= 64 (checked at init).  The CLOCK result is unchanged whenever it found a slot.
        for (int s = 0; s < a.n_slots && got < 0; ++s) {
            const int old = ((volatile int32_t*) a.own)[a.own_off + s];
            if (old >= 0 && old / 256 == a.il && s_sel[old % 256]) continue;   // this layer reads it
            if (atomicCAS(&a.own[a.own_off + s], old, key) != old) continue;
            got = s;
            if (old >= 0) a.res_all[old] = -1;
        }
        if (got >= 0) {
            a.res[e] = got;
            a.ref[a.own_off + got] = 1;
            const int m = atomicAdd(&s_n, 1);
            a.copy_list[1 + 2 * m] = e;
            a.copy_list[2 + 2 * m] = got;
            const uint32_t q = atomicAdd(&a.dlog_n[0], 1u);
            if (q < a.log_cap) {
                a.dlog[2 * q] = key;
                a.dlog[2 * q + 1] = a.own_off + got;
            } else {
                atomicOr(&a.dlog_n[1], 1u);
            }
        } else {
            atomicAdd(&a.dlog_n[2], 1u);   // no slot: res[e] stays -1, resident_plan empties the plan and sets plan_err
        }
    }
    __syncthreads();
    if (e == 0) a.copy_list[0] = s_n;
    if (a.box == nullptr) return;
    // V5c: the plan's view of res (-2 = CPU), the job's entries and the layer's expert input rows into the box, then seq_post
    a.res_plan[e] = cpu ? -2 : a.res[e];
    s_cpu[e] = cpu ? 1 : 0;
    __syncthreads();
    int32_t* b_ent = (int32_t*) (a.box + FLE_BASALT_MOEHYBRID_HDR);
    int32_t* b_eid = b_ent + a.max_ent;
    float4* b_x = (float4*) (b_eid + a.max_ent);
    for (int j = e; j < n; j += blockDim.x) {
        const int x = ids[j];
        if (x >= 0 && x < 256 && s_cpu[x]) {
            const int m = atomicAdd(&s_nc, 1);
            b_ent[m] = j;
            b_eid[m] = x;
            a.hyb_ent[m] = j;
        }
    }
    __syncthreads();
    const int nc = s_nc;
    if (nc > 0) {
        const float4* src = (const float4*) a.mixed;
        for (int i = e; i < a.T * (N / 4); i += blockDim.x) b_x[i] = src[i];
        __threadfence_system();
    }
    __syncthreads();
    if (e == 0) {
        if (nc > 0) {
            auto* hb = (fle_basalt_moehybrid_box*) a.box;
            hb->il = (uint32_t) a.il;
            hb->n_tok = (uint32_t) a.T;
            hb->n_ent = (uint32_t) nc;
            __threadfence_system();
            const uint32_t job = a.hyb_ctr[0] + 1u;
            a.hyb_ctr[0] = job;
            a.hyb_ctr[1] = job;
            a.hyb_ctr[2] = (uint32_t) nc;
            hb->seq_post = job;
            __threadfence_system();
        } else {
            a.hyb_ctr[1] = 0u;
        }
    }
}

// V5c, Basalt side: wait for FLE's CPU pool (bounded) and copy its rows into the entries' rows of `parts`, before the combine
__global__ void moe_hybrid_join_kernel(const uint8_t* box, const uint32_t* __restrict__ ctr, const int32_t* __restrict__ ent, const float* out_rows,
                                       float* __restrict__ parts, uint32_t* plan_err, unsigned long long timeout_ns) {
    const uint32_t job = ctr[1];
    if (job == 0u) return;
    __shared__ int s_ok;
    if (threadIdx.x == 0) {
        const auto* hb = (const fle_basalt_moehybrid_box*) box;
        unsigned long long t0, t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        int ok = 1;
        while ((int32_t) (hb->seq_done - job) < 0) {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            if (t - t0 > timeout_ns) {
                ok = 0;
                break;
            }
            __nanosleep(256);
        }
        if (!ok) {
            *(volatile uint32_t*) plan_err = 3u;   // FLE stops: the CPU pool did not answer
            __threadfence_system();
        }
        __threadfence();
        s_ok = ok;
    }
    __syncthreads();
    if (!s_ok) return;
    const int nc = (int) ctr[2];
    for (int q = blockIdx.x; q < nc; q += gridDim.x) {
        float4* dst = (float4*) (parts + (size_t) ent[q] * N);
        const float4* src = (const float4*) (out_rows + (size_t) q * N);
        for (int i = threadIdx.x; i < N / 4; i += blockDim.x) dst[i] = __ldcv(src + i);
    }
}

// V5c: resident_plan without the CPU entries (res_plan[e] == -2): they get no entry of the plan
__global__ void __launch_bounds__(K::kResidentPlanMax) resident_plan_cpu_kernel(const int32_t* ids, int n, int k, const int32_t* res, int n_expert,
                                                                                const uint8_t* cache_base, long long blob, int32_t* pl, long long capx,
                                                                                uint32_t* plan_err) {
    K::resident_plan_block<true>((int) threadIdx.x, ids, n, k, res, n_expert, cache_base, nullptr, blob, pl, capx, nullptr, 0u, plan_err);
}

__global__ void moe_stage_copy_kernel(const int32_t* __restrict__ copy_list, const uint8_t* hg, const uint8_t* hu, const uint8_t* hd, uint8_t* bg,
                                      uint8_t* bu, uint8_t* bd, unsigned long long sg, unsigned long long sd) {
    const unsigned long long n = (unsigned long long) copy_list[0];
    const unsigned long long ug = sg / 16, ud = sd / 16, per = 2 * ug + ud, total = n * per;
    for (unsigned long long i = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (unsigned long long) gridDim.x * blockDim.x) {
        const unsigned long long m = i / per;
        unsigned long long w = i - m * per;
        const unsigned long long e = (unsigned long long) copy_list[1 + 2 * m], s = (unsigned long long) copy_list[2 + 2 * m];
        const uint4* src;
        uint4* dst;
        if (w < ug) {
            src = (const uint4*) (hg + e * sg) + w;
            dst = (uint4*) (bg + s * sg) + w;
        } else if (w < 2 * ug) {
            w -= ug;
            src = (const uint4*) (hu + e * sg) + w;
            dst = (uint4*) (bu + s * sg) + w;
        } else {
            w -= 2 * ug;
            src = (const uint4*) (hd + e * sd) + w;
            dst = (uint4*) (bd + s * sd) + w;
        }
        *dst = *src;
    }
}

// Marble MoE, LOSSY ("Cache-Bias", FLE 1.2.x g_cache_bias / FLE_MOE_CACHE_BIAS_LAYERS): the experts that have a slot get `bias` added to
// their softmax probability for the selection only; the weights are the unbiased probabilities of the selected experts, renormalised
// (norm = true).  Fewer misses, other routing: KLD gate +0.0017 per text.  One block of 256 threads per token.
__global__ void __launch_bounds__(256) moe_bias_route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wts,
                                                             const int32_t* __restrict__ res, float bias, int k) {
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    __shared__ float s_p[256];
    __shared__ int s_sel[KT];
    const int t = blockIdx.x, e = threadIdx.x;
    const float x = logits[(size_t) t * 256 + e];
    s_v[e] = x;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (e < o) s_v[e] = fmaxf(s_v[e], s_v[e + o]);
        __syncthreads();
    }
    const float m = s_v[0];
    __syncthreads();
    const float ex = expf(x - m);
    s_v[e] = ex;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (e < o) s_v[e] += s_v[e + o];
        __syncthreads();
    }
    const float p = ex / s_v[0];
    s_p[e] = p;
    float score = p + (res[e] >= 0 ? bias : 0.0f);
    __syncthreads();
    for (int r = 0; r < k; ++r) {
        s_v[e] = score;
        s_i[e] = e;
        __syncthreads();
        for (int o = 128; o > 0; o >>= 1) {
            if (e < o) {
                const float a = s_v[e], b = s_v[e + o];
                if (b > a || (b == a && s_i[e + o] < s_i[e])) { s_v[e] = b; s_i[e] = s_i[e + o]; }
            }
            __syncthreads();
        }
        if (e == 0) s_sel[r] = s_i[0];
        __syncthreads();
        if (e == s_sel[r]) score = -INFINITY;
        __syncthreads();
    }
    if (e == 0) {
        float sum = 0.0f;
        for (int r = 0; r < k; ++r) sum += s_p[s_sel[r]];
        for (int r = 0; r < k; ++r) {
            ids[(size_t) t * k + r] = s_sel[r];
            wts[(size_t) t * k + r] = s_p[s_sel[r]] / sum;
        }
    }
}

// FLE_BASALT_MOE_CACHE_BIAS=<x> (global) and FLE_BASALT_MOE_CACHE_BIAS_LAYERS="lo-hi:x,..." (per layer range, as FLE 1.2.x): 0 = off (lossless path)
float moe_cache_bias(int il) {
    static const std::vector<std::pair<std::pair<int, int>, float>> table = [] {
        std::vector<std::pair<std::pair<int, int>, float>> t;
        const char* e = std::getenv("FLE_BASALT_MOE_CACHE_BIAS_LAYERS");
        if (e == nullptr || *e == 0) return t;
        std::string s(e);
        size_t pos = 0;
        while (pos < s.size()) {
            size_t end = s.find(',', pos);
            if (end == std::string::npos) end = s.size();
            const std::string item = s.substr(pos, end - pos);
            const size_t colon = item.find(':');
            if (colon != std::string::npos) {
                const std::string range = item.substr(0, colon);
                const size_t dash = range.find('-');
                const int lo = std::atoi(range.c_str());
                const int hi = dash == std::string::npos ? lo : std::atoi(range.c_str() + dash + 1);
                t.push_back({{lo, hi}, (float) std::atof(item.c_str() + colon + 1)});
            }
            pos = end + 1;
        }
        return t;
    }();
    static const float global = std::getenv("FLE_BASALT_MOE_CACHE_BIAS") != nullptr ? (float) std::atof(std::getenv("FLE_BASALT_MOE_CACHE_BIAS")) : 0.0f;
    static bool said = false;
    if (!said) {
        said = true;
        if (global > 0.0f || !table.empty())
            std::fprintf(stderr, "fle-basalt moe-cache: LOSSY cache bias on (FLE_BASALT_MOE_CACHE_BIAS=%g, %zu layer ranges): cached experts get the bonus on their probability for the selection\n", global,
                         table.size());
    }
    for (const auto& r : table)
        if (il >= r.first.first && il <= r.first.second) return r.second;
    return global;
}

// the plan of a cached layer: route, stage the misses, copy them, plan every entry as resident (same ids / weights / plan as native_router_plan)
void moe_cached_plan(Shadow& c, const Layer& L, const MoeStage& S, cudaStream_t cs) {
    const Experts& E = L.experts;
    const int T = c.T;
    const float bias = moe_cache_bias(L.il);
    if (bias > 0.0f) {
        moe_bias_route_kernel<<<T, 256, 0, cs>>>(c.logits, c.ids, c.wts, E.res, bias, KT);
        CK(cudaGetLastError());
    } else {
        K::native_router_multi(c.logits, c.ids, c.wts, T, NE, KT, cs, true);
    }
    MoeStageK a;
    a.res = E.res; a.res_all = S.res_all; a.own = S.own; a.ref = S.ref; a.hand = S.hand; a.copy_list = S.copy_list;
    a.dlog = S.dlog; a.dlog_n = S.dlog_n; a.log_cap = S.log_cap;
    a.own_off = E.own_off; a.n_slots = E.n_slots; a.grp = E.grp; a.il = L.il;
    a.box = S.box_dev; a.res_plan = S.res_plan; a.hyb_ctr = S.hyb_ctr; a.hyb_ent = S.hyb_ent; a.mixed = c.mixed2; a.T = T;
    a.max_rows = S.hyb_max_rows; a.max_ent = S.hyb_max_ent;
    moe_stage_kernel<<<1, 256, 0, cs>>>(c.ids, T * KT, a);
    CK(cudaGetLastError());
    static const int copy_blocks = std::getenv("FLE_BASALT_MOE_CACHE_BLOCKS") != nullptr ? std::max(1, std::atoi(std::getenv("FLE_BASALT_MOE_CACHE_BLOCKS"))) : 64;
    moe_stage_copy_kernel<<<copy_blocks, 256, 0, cs>>>(S.copy_list, E.hg, E.hu, E.hd, const_cast<uint8_t*>(E.gate), const_cast<uint8_t*>(E.up),
                                                       const_cast<uint8_t*>(E.down), (unsigned long long) E.g_stride, (unsigned long long) E.d_stride);
    CK(cudaGetLastError());
    if (S.box_dev != nullptr) {   // V5c: the CPU entries get no entry of the plan; moe_hybrid_join fills their rows
        resident_plan_cpu_kernel<<<1, K::kResidentPlanMax, 0, cs>>>(c.ids, T * KT, KT, S.res_plan, NE, E.gate, (long long) E.g_stride, c.plan, c.capx,
                                                                    c.plan_err);
        CK(cudaGetLastError());
        return;
    }
    K::resident_plan(c.ids, T * KT, KT, E.res, NE, E.gate, nullptr, (long long) E.g_stride, c.plan, c.capx, nullptr, 0, cs, c.plan_err);
}

// V5c: the rows FLE's CPU pool computed for this layer, into `parts` before the combine (nothing when the layer had no CPU entry)
void moe_hybrid_join(Shadow& c, const MoeStage& S, cudaStream_t cs) {
    const float* out = (const float*) (S.box_dev + FLE_BASALT_MOEHYBRID_HDR + 8ull * S.hyb_max_ent + 4ull * N * S.hyb_max_tok);
    moe_hybrid_join_kernel<<<8, 256, 0, cs>>>(S.box_dev, S.hyb_ctr, S.hyb_ent, out, c.parts, c.plan_err, S.hyb_timeout_ns);
    CK(cudaGetLastError());
}

// FLE_BASALT_KOMBI_PDL (default 1, with FLE_BASALT_PDL=1): the combine and the read after a layer are launched as programmatic dependents
bool kombi_pdl() {
    static const bool on = K::fle_schalter("FLE_BASALT_KOMBI_PDL", 1) != 0;
    return on;
}
// FLE_BASALT_KOMBI_LESEN=<n> (default 2, Basalt's kHcFp8StreamColumns): windows of 2..n rows leave the combine to the next read, when that read runs on FP8 rows
bool kombi_im_lesen(const HcHalf& next, int T) {
    static const int n = K::fle_schalter("FLE_BASALT_KOMBI_LESEN", K::kHcFp8StreamColumns);
    return T > 1 && T <= n && K::hc_fp8_mix_has((const uint16_t*) next.down.key);
}

// FLE_BASALT_ROUTER: 2 (default) = router, shared gate, top-8 and plan in one kernel (up to 8 rows), 1 = the plan kernel with v0.10.0's selection, 0 = as before
bool router_ganz() {
    static const bool on = K::fle_schalter("FLE_BASALT_ROUTER", 2) >= 2;
    return on;
}
// FLE_BASALT_SHEXP_ZWEIG (bits, default 7, 0 = as before): 1 = the shared expert's branch forks right after the read (its gate input comes from the router's launch, which the branch
// or the combine waits for), 2 = the read writes the branch's q8_1 rows, 4 = the combine kernel applies the shared gate (windows of 2 and more rows with a combine of their own)
int shexp_zweig() {
    static const int teile = K::fle_schalter("FLE_BASALT_SHEXP_ZWEIG", 7);
    return teile;
}

// FLE_BASALT_MID_VORAB=<n> (default 0): while the router and the plan of a layer run, when nothing streams from the card's memory, the last n qkv tiles of every block of the next GDN
// layer's middle kernel come into the L2 (n x 2.7 MB as int8 rows, n x 1.5 MB as NVFP4 rows; the experts in between are read evict-first).  In front of an attention layer: the same bytes
// from the start of its query projection.  Weights only: no result changes.  FLE_BASALT_MID_VORAB_ORT: 1 (default) after the FFN block's read, 0 before it.
int mid_vorab() {
    static const int n = K::fle_schalter("FLE_BASALT_MID_VORAB", 0);
    return n < 0 ? 0 : n > 8 ? 8 : n;
}
int mid_vorab_ort() {
    static const int ort = K::fle_schalter("FLE_BASALT_MID_VORAB_ORT", 1);
    return ort;
}
void vorab(Shadow& c, const Layer& nx) {
    K::PdlScope ps(false);
    CK(cudaEventRecord(c.ev_vor, c.cs));
    CK(cudaStreamWaitEvent(c.s_vor, c.ev_vor, 0));
    if (nx.qsa) {
        const size_t zeile = nx.fq != nullptr ? K::fp4_row_bytes(N) : nx.t_q == K::kNativeI8Row ? (size_t) N : (size_t) N / 32 * 34, alles = (size_t) NH * 2 * HD * zeile;
        K::dense_tc_l2_prefetch(nx.fq != nullptr ? nx.fq : nx.wq, std::min(alles, (size_t) mid_vorab() * 82 * 16 * zeile), c.s_vor);
    } else {
        K::mid_chain_neu_vorab(c.mid_fp4 ? K::kFleFp4Row : nx.t_q, c.mid_fp4 ? nx.fq : nx.wq, mid_vorab(), c.s_vor);
    }
    CK(cudaEventRecord(c.ev_vor_da, c.s_vor));
    c.vor_offen = true;
}

// next: the layer after this one in a window (nullptr: none, or not a window)
void ffn_part(Shadow& c, const Layer& L, bool combine, const Layer* next = nullptr) {
    cudaStream_t cs = c.cs;
    const int T = c.T;
    const bool sh_frueh = (shexp_zweig() & 1) != 0, sh_xq = (shexp_zweig() & 2) != 0, sh_komb = (shexp_zweig() & 4) != 0 && combine && T > 1;
    {
        // V2w (FLE_BASALT_PDL): Basalt's record_layer: the FFN read after the out projection's kernel, the router pair and the plan after it, all programmatic dependents; the
        // read lets the pair in early.  In a QSA layer the read's first launch stays plain (FLE's QSA middle is not Basalt's verify QSA: what precedes it is not pinned down),
        // unless FLE_BASALT_QSA_FENSTER chains that middle: then the output projection precedes it
        K::PdlScope ps(c.pdl_run, L.qsa && (qsa_fenster() & 2) == 0);
        {
            K::HcFusedArgs h;
            h.n_embd = N; h.T = T; h.R = c.R; h.R_out = c.R; h.apply = true;
            h.bo_prev = c.bo; h.inj_prev = c.inj;
            h.w_norm = L.ffn.norm;
            h.w_down = (const uint16_t*) L.ffn.down.key; h.w_up = (const uint16_t*) L.ffn.up.key; h.w_inject = (const uint16_t*) L.ffn.inject.key;
            h.eps = EPS; h.lo = c.lo; h.rs = c.rs; h.inject_out = c.inj2; h.mixed = c.mixed2; h.xn = c.xn;
            h.next_early = c.pdl_run;
            if (sh_xq) h.xq = L.shexp.q8_1;
            K::hc_fused_read(h, cs);
        }
        if (sh_frueh) CK(cudaEventRecord(c.ev_pair, cs));   // the side stream forks here, beside the router (no node on cs)
        if (next != nullptr && mid_vorab() > 0 && mid_vorab_ort() != 0) vorab(c, *next);
        const bool ganz = router_ganz() && !L.experts.stage && T <= 8;
        if (ganz) {
            K::ResidentPlanArgs pa;
            pa.res = L.experts.res; pa.n_expert = NE; pa.cache_base = L.experts.gate; pa.slot_off = L.experts.slot_off;
            pa.blob = (long long) L.experts.g_stride; pa.plan = c.plan; pa.capx = c.capx; pa.plan_err = c.plan_err;
            K::native_router_pair_plan_2048(c.mixed2, N, L.router, c.logits, L.shexp_gate, c.sh_g, c.ids, c.wts, T, true, pa, c.route_done, cs);
        } else {
            K::bf16_gemv_fp32_mmvf_pair(c.mixed2, N, L.router, c.logits, NE, NE, L.shexp_gate, c.sh_g, 1, 1, N, T, cs);
        }
        if (!sh_frueh) CK(cudaEventRecord(c.ev_pair, cs));   // no node on cs (the fork of the side stream)
        else if (!sh_komb) CK(cudaEventRecord(c.ev_rg, cs));
        if (ganz) {
        } else if (L.experts.stage) {
            // Marble MoE (FLE_BASALT_MOE_CACHE): router and resident plan of moe_cached_plan take the scope like native_router_plan
            // (launch_pdl kernels wait with pdl_wait); its own staging kernels launch the plain way
            moe_cached_plan(c, L, c.W->stage, cs);
        } else {
            K::ResidentPlanArgs pa;
            pa.res = L.experts.res; pa.n_expert = NE; pa.cache_base = L.experts.gate; pa.slot_off = L.experts.slot_off;
            pa.blob = (long long) L.experts.g_stride; pa.plan = c.plan; pa.capx = c.capx; pa.plan_err = c.plan_err;
            K::native_router_plan(c.logits, c.ids, c.wts, T, NE, KT, true, pa, cs);
        }
    }
    CK(cudaStreamWaitEvent(c.side, c.ev_pair, 0));
    K::shared_expert_multi(T, c.mixed2, L.shexp, nullptr, c.sh_gate, c.sh_up, c.sh_g, c.shared, N, 512, c.side, sh_frueh && !sh_komb ? (void*) c.ev_rg : nullptr, sh_xq, !sh_komb);
    CK(cudaEventRecord(c.ev_join, c.side));
    const bool nv_tiles = nvfp4_tiles(L.experts);   // fp4 variant: the tiles read the FP32 rows themselves
    if (!nv_tiles) K::quantize_q8_1_rows(c.mixed2, T, N, c.nat_xq, cs);
    {
        const int32_t* p_counts = c.plan;
        const int32_t* p_start = c.plan + 4;
        const int32_t* p_dst = p_start + c.capx + 1;
        const int32_t* p_tok = p_dst + c.capx;
        const unsigned long long* p_ptr = (const unsigned long long*) (c.plan + c.ptr_off);
        if (nv_tiles) nvfp4_window(L, p_ptr, p_start, p_counts, p_dst, p_tok, T, c.mixed2, c.nat_xq, c.scratch, c.parts, c.pdl_run, cs);
        else K::native_expert_grouped(L.experts.L, p_ptr, p_start, p_counts, p_dst, p_tok, KT * T, KT * T, c.nat_xq, c.scratch, c.parts, cs, 0);
        if (L.experts.nvfp4) nvfp4_check(L, p_ptr, p_start, p_counts, p_dst, p_tok, T, c.mixed2, c.parts, cs);   // FLE_BASALT_NVFP4_CHECK
    }
    if (L.experts.stage && c.W->stage.box_dev != nullptr) moe_hybrid_join(c, c.W->stage, cs);   // V5c (LOSSY): rows of the CPU entries
    CK(cudaStreamWaitEvent(cs, c.ev_join, 0));
    if (next == nullptr && c.vor_offen) {
        CK(cudaStreamWaitEvent(cs, c.ev_vor_da, 0));
        c.vor_offen = false;
    }
    if (combine) {
        // Basalt's record_moe: the combine is a programmatic dependent of the experts' last kernel (it still waits for the shared branch: the event above)
        K::PdlScope pc(c.pdl_run && kombi_pdl());
        K::native_moe_combine_multi(c.parts, c.wts, c.shared, c.moe_out, N, KT, T, cs, sh_komb ? c.sh_g : nullptr);
    }
}

// FLE (Basalt-Port S4b, 10.12.2026): Diagnose FLE_BASALT_DIAG_TAP=PFAD (Standard aus; nur mit FLE_BASALT_GRAPH=0, sonst ausgeschaltet).  Schreibt fuer die ersten
// FLE_BASALT_DIAG_CALLS (Standard 3) Aufrufe von run_step je Schicht Zwischenwerte der ZEILE 0 (rohe Bytes) nach PFAD: Satz = int32 call, T, il, nbytes, namelen; name; Daten.
// Zweck: den Rechenweg T = 1 und das Fenster T >= 2 mit gleichem Zustand (erster Aufruf nach der Uebergabe) Bit fuer Bit vergleichen und die erste abweichende Stelle finden.
struct DiagTap {
    bool init = false, on = false;
    FILE* f = nullptr;
    int n_call = -1, max_calls = 3;
};
DiagTap g_tap;

void tap_begin(const Shadow& c) {
    if (!g_tap.init) {
        g_tap.init = true;
        const char* p = std::getenv("FLE_BASALT_DIAG_TAP");
        if (p != nullptr && *p != 0) {
            if (c.use_graph) {
                std::fprintf(stderr, "fle-basalt: FLE_BASALT_DIAG_TAP needs FLE_BASALT_GRAPH=0; tap off\n");
            } else {
                g_tap.f = std::fopen(p, "wb");
                g_tap.on = g_tap.f != nullptr;
                if (std::getenv("FLE_BASALT_DIAG_CALLS") != nullptr) g_tap.max_calls = std::atoi(std::getenv("FLE_BASALT_DIAG_CALLS"));
            }
        }
    }
    ++g_tap.n_call;
}

void tap(const Shadow& c, int il, const char* name, const void* p, size_t bytes) {
    if (!g_tap.on || g_tap.n_call >= g_tap.max_calls) return;
    CK(cudaStreamSynchronize(c.cs));
    CK(cudaStreamSynchronize(c.side));
    for (cudaStream_t q : c.qs) CK(cudaStreamSynchronize(q));
    std::vector<char> h(bytes);
    CK(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost));
    const int32_t head[5] = {g_tap.n_call, c.T, il, (int32_t) bytes, (int32_t) std::strlen(name)};
    std::fwrite(head, 4, 5, g_tap.f);
    std::fwrite(name, 1, head[4], g_tap.f);
    std::fwrite(h.data(), 1, bytes, g_tap.f);
    std::fflush(g_tap.f);
}

// FLE_BASALT_PLE_NEBEN (default 1, 0 = as before): a window's PLE projections (key 2048 -> 8192, value 2048 -> 2048) read only the host's n-gram rows, so they run on two streams
// of their own beside layer 0's FFN block (Basalt's ple_fork: forked after layer 0's middle, joined before layer 1, so no mid chain runs beside them)
bool ple_neben() {
    static const bool on = K::fle_schalter("FLE_BASALT_PLE_NEBEN", 1) != 0;
    return on;
}

void run_step(Shadow& c) {
    const Weights& W = *c.W;
    cudaStream_t cs = c.cs;
    const int T = c.T;
    tap_begin(c);
    // FLE (Basalt-Port S4b, 10.12.2026): Diagnose FLE_BASALT_DIAG_T1WIN=MASKE (Standard 0 = aus): T = 1 rechnet Teile des Fensterwegs.  Bit 1: PLE ueber die Fensterkerne (native_ple_window mit einer Zeile)
    // statt apply_pending + ple_block; Bit 2: der Combine der Experten getrennt (native_moe_combine_multi) statt im naechsten hc_fused_read.
    static const int dg = std::getenv("FLE_BASALT_DIAG_T1WIN") != nullptr ? std::atoi(std::getenv("FLE_BASALT_DIAG_T1WIN")) : 0;
    const bool expl = c.explicit_apply && T == 1;   // the explicit apply is a T = 1 check form; windows always use the fused form
    // V2w (FLE_BASALT_PDL): only the plain chain form (no explicit apply, no T = 1 diagnosis mask, no tap); the mid chains count from 0 in every chain (graph)
    c.pdl_run = c.pdl && !expl && dg == 0 && !g_tap.on;
    c.mid_ord = 0;
    K::broadcast_streams(c.emb, c.R, N, HC, T, cs);
    tap(c, -1, "R0", c.R, (size_t) D * 4);
    bool pending = false;
    bool parts_open = false;   // the layer before left its combine to this read (T = 1, or kombi_im_lesen)
    bool after_ffn = false;    // cs ends in the layer before's combine or experts: this read may be their programmatic dependent
    bool ple_offen = false;    // FLE_BASALT_PLE_NEBEN: the PLE projections run on their streams
    for (int il = 0; il < NL; ++il) {
        const Layer& L = W.layers[il];
        if (il == 1 && T == 1 && !(dg & 1)) {   // PLE on R after layer 0 (explicit apply), the result replaces R
            if (pending) { apply_pending(c, W.layers[0].attn); pending = false; }
            K::PleOut po;
            po.gate = c.ple_gate; po.gated = c.ple_gated; po.normalized = c.ple_norm; po.conv = c.ple_conv; po.result = c.R;
            po.key = c.ple_key; po.value = c.ple_value;
            K::ple_block(c.ple_emb, c.R, c.ple_hist, W.ple1, po, c.ple_scratch, cs);
            K::ple_history_advance(c.ple_hist, c.ple_norm, cs);
        } else if (il == 1) {   // PLE window (T rows): layer 0's pending write is applied inside native_ple_window; the history advances over all rows, hist_snap keeps the state after each
            if (ple_offen) {
                CK(cudaStreamWaitEvent(cs, c.ev_ple[1], 0));
                CK(cudaStreamWaitEvent(cs, c.ev_ple[2], 0));
            } else {
                K::ple_key_rows(c.ple_emb, T, W.ple1, c.ple_key, c.ple_scratch, cs);
                K::bf16_gemv_fp32_mmvf_multi(c.ple_emb, N, W.ple1.value_bf16, c.ple_value, N, N, N, T, cs);
            }
            static const bool win_old = std::getenv("FLE_BASALT_WINPLE") != nullptr && std::strcmp(std::getenv("FLE_BASALT_WINPLE"), "1") == 0;
            if (T == 1 || win_old) {
                K::PleWindowArgs pa;
                pa.R = c.R; pa.block_out = c.moe_out; pa.inject = c.inj2; pa.key = c.ple_key; pa.value = c.ple_value;
                pa.history = c.ple_hist; pa.hist_snap = c.ple_snap; pa.scratch = c.ple_win; pa.T = T;
                K::native_ple_window(pa, W.ple1, cs);
            } else {
                // FLE (Basalt-Port S4b, 10.12.2026): the rows' PLE on the T = 1 arithmetic.  native_ple_window (pending write and postops in its own two launches) differs from the T = 1 step
                // (apply_pending, then ple_block = the same projections and native_ple_postops) in the last bits of every window row, which the 40 layers amplify (S4b: the layer-by-layer taps of a T = 1
                // step and of window row 0 are bit-identical everywhere else).  So: the pending write of all rows as apply_pending does it (one hc_fused launch, per row the T = 1 arithmetic), the projections
                // batched (bitwise per row as in ple_block, see ple_key_rows), then per row native_ple_postops (ple_block_projected) on that row, the history advance and the copy of the advanced history.
                apply_pending(c, W.layers[0].attn);
                for (int t = 0; t < T; ++t) {
                    K::PleOut po;
                    po.gate = c.ple_gate; po.gated = c.ple_gated; po.normalized = c.ple_norm; po.conv = c.ple_conv; po.result = c.R + (size_t) t * D;
                    K::ple_block_projected(c.ple_key + (size_t) t * D, c.ple_value + (size_t) t * N, c.R + (size_t) t * D, c.ple_hist, W.ple1, po, c.ple_scratch, cs);
                    K::ple_history_advance(c.ple_hist, c.ple_norm, cs);
                    CK(cudaMemcpyAsync(c.ple_snap + (size_t) t * PLE_HIST_FLOATS, c.ple_hist, PLE_HIST_FLOATS * 4, cudaMemcpyDeviceToDevice, cs));
                }
            }
            pending = false;
        }
        {
            // V2w (FLE_BASALT_PDL): the read follows a combine, a copy or a wait: its first launch is plain (Basalt: PdlScope(pdl, !after_kernel)); in a GDN layer it lets the mid
            // chain in early (its first pair tiles are issued by the time the read ends)
            // FLE_BASALT_KOMBI_PDL: after a layer's FFN block its first launch is a dependent as well (Basalt's after_kernel)
            K::PdlScope ps(c.pdl_run, !(after_ffn && kombi_pdl()));
            K::HcFusedArgs h;
            h.n_embd = N; h.T = T; h.R = c.R; h.R_out = c.R; h.apply = pending;
            h.bo_prev = c.moe_out; h.inj_prev = c.inj2;
            if (pending && parts_open) { h.c_parts = c.parts; h.c_w = c.wts; h.c_shared = c.shared; h.c_k = KT; }
            h.w_norm = L.attn.norm;
            h.w_down = (const uint16_t*) L.attn.down.key; h.w_up = (const uint16_t*) L.attn.up.key; h.w_inject = (const uint16_t*) L.attn.inject.key;
            h.eps = EPS; h.lo = c.lo; h.rs = c.rs; h.inject_out = c.inj; h.mixed = c.mixed; h.xn = c.xn; h.xq = c.xq;
            h.next_early = c.pdl_run && (!L.qsa || (qsa_fenster() & 2) != 0);   // a QSA layer: the query projection follows
            K::hc_fused_read(h, cs);
        }
        pending = false;
        tap(c, il, "mixed", c.mixed, (size_t) N * 4);
        if (L.qsa) qsa_mid(c, L, il);
        else gdn_mid(c, L, il);
        tap(c, il, "bo", c.bo, (size_t) N * 4);
        if (il == 0 && T > 1 && ple_neben()) {
            CK(cudaEventRecord(c.ev_ple[0], cs));
            for (cudaStream_t q : c.ple_s) CK(cudaStreamWaitEvent(q, c.ev_ple[0], 0));
            K::bf16_gemv_fp32_mmvf_multi(c.ple_emb, N, W.ple1.value_bf16, c.ple_value, N, N, N, T, c.ple_s[1]);
            CK(cudaEventRecord(c.ev_ple[2], c.ple_s[1]));
            K::ple_key_rows(c.ple_emb, T, W.ple1, c.ple_key, c.ple_scratch, c.ple_s[0]);
            CK(cudaEventRecord(c.ev_ple[1], c.ple_s[0]));
            ple_offen = true;
        }
        // T = 1: the next read forms the combine from the parts (c_parts); windows combine in the layer, unless kombi_im_lesen gives it to the next read
        const bool combine = expl || il == 0 || (T > 1 && !kombi_im_lesen(il + 1 < NL ? W.layers[il + 1].attn : W.head.hc, T)) || (dg & 2) != 0;
        const Layer* const next = il + 1 < NL ? &W.layers[il + 1] : nullptr;
        if (next != nullptr && mid_vorab() > 0 && mid_vorab_ort() == 0) vorab(c, *next);
        ffn_part(c, L, combine, next);
        parts_open = !combine;
        after_ffn = il > 0 && !L.experts.stage;   // layer 1 starts with the PLE block: its read follows other kernels
        tap(c, il, "mixed2", c.mixed2, (size_t) N * 4);
        tap(c, il, "router", c.logits, (size_t) NE * 4);
        tap(c, il, "ids", c.ids, (size_t) KT * 4);
        tap(c, il, "wts", c.wts, (size_t) KT * 4);
        tap(c, il, "shared", c.shared, (size_t) N * 4);
        tap(c, il, "parts", c.parts, (size_t) KT * N * 4);
        pending = true;
        if (expl) { apply_pending(c, L.attn); pending = false; }
    }
    {
        K::HcFusedArgs h;
        h.n_embd = N; h.T = T; h.R = c.R; h.R_out = c.R; h.apply = pending; h.bo_prev = c.moe_out; h.inj_prev = c.inj2;
        if (pending && parts_open) { h.c_parts = c.parts; h.c_w = c.wts; h.c_shared = c.shared; h.c_k = KT; }
        K::PdlScope ps(c.pdl_run && after_ffn && kombi_pdl());
        h.w_norm = W.head.hc.norm;
        h.w_down = (const uint16_t*) W.head.hc.down.key; h.w_up = (const uint16_t*) W.head.hc.up.key;
        h.eps = EPS; h.lo = c.lo; h.rs = c.rs; h.mixed = c.head_mixed; h.xn = c.xn;
        K::hc_fused_read(h, cs);
    }
    if (c.vh.planes != nullptr) {
        c.vh.run(c.head_mixed, c.head_logits, VOCAB, T, cs, c.pdl_run);   // FLE_BASALT_VHEAD: the list length is a device word (0: every row exact), so one captured graph serves both
    } else {
    K::native_quantize_q8_1(c.head_mixed, c.xq, N, T, cs);
    K::native_mmvq(W.head.t_out, W.head.w, c.xq, c.head_logits, N, VOCAB, T, cs);   // P3: FLE's type (Q8_0 on the production quant)
    }
    c.pdl_run = false;   // V2w: nothing outside the chain launches with the attribute
    tap(c, NL, "head_mixed", c.head_mixed, (size_t) N * 4);
    tap(c, NL, "head_logits", c.head_logits, (size_t) VOCAB * 4);
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

thread_local std::string g_err;

int fail(const std::string& s) {
    g_err = s;
    set_last_error(s);
    return FLE_BASALT_E_CUDA;
}
int fail_code(int code, const std::string& s) {   // S6: a failure the host can recover from (FLE_BASALT_E_WAIT)
    g_err = s;
    set_last_error(s);
    return code;
}

}  // namespace

namespace {
// Diagnostic (FLE_BASALT_CHECKPOOL=1): Basalt's pooled keys of the closed blocks (built from the raw keys at the hand-over) against the pooled keys FLE's own graph wrote
// (second half of the last cell of each block, f16).  S2b writes Basalt's pooled key into that place when a block closes, so the two must be the same quantity.
void pool_diag(Shadow& s, const fle_basalt_cells& cells, int pos) {
    const int nb = pos / 4;
    double worst_abs = 0, worst_ref = 0, sum_d2 = 0, sum_r2 = 0;
    for (int il = 0; il < NL; ++il) {
        if (!s.W->layers[il].qsa) continue;
        std::vector<float> bp((size_t) nb * ID);
        CK(cudaMemcpy(bp.data(), s.q[il].idx_pooled, bp.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<__half> fp((size_t) nb * ID);
        CK(cudaMemcpy2D(fp.data(), ID * 2, (const char*) cells.idx[il] + 3 * (size_t) cells.idx_row_bytes + ID * 2, 4 * (size_t) cells.idx_row_bytes, ID * 2, (size_t) nb, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < bp.size(); ++i) {
            const double f = __half2float(fp[i]), b = bp[i];
            worst_abs = std::max(worst_abs, std::fabs(f - b));
            worst_ref = std::max(worst_ref, std::fabs(f));
            sum_d2 += (f - b) * (f - b);
            sum_r2 += f * f;
        }
    }
    std::fprintf(stderr, "fle-basalt: pooled-key check at position %d (%d blocks x 10 layers): max |FLE - Basalt| = %.5f (max |FLE| = %.3f), relative L2 = %.3e\n", pos, nb, worst_abs, worst_ref,
                 std::sqrt(sum_d2 / std::max(sum_r2, 1e-30)));
}
}  // namespace

namespace fle_basalt {   // fle_prompt.h: the write-back's conversions for a state inside a prompt chunk, into device buffers of the chain
void state_row_gdn(const float* arena, float* s, float* r, bool replay, cudaStream_t cs) {
    static_assert(kRowS == GDN_S_FLOATS && kRowR == GDN_FLOATS - GDN_S_FLOATS && kRowPle == PLE_HIST_FLOATS, "fle_prompt.h: sizes of FLE's recurrent rows");
    k_gdn_untranspose(arena, s, cs);
    if (replay) k_hist_to_replay(arena + GDN_S_FLOATS, r, C, 3, cs);
    else CK(cudaMemcpyAsync(r, arena + GDN_S_FLOATS, kRowR * 4, cudaMemcpyDeviceToDevice, cs));
    CK(cudaGetLastError());
}
void state_row_ple(const float* arena, float* p, bool replay, cudaStream_t cs) {
    if (replay) k_hist_to_replay(arena, p, PLE_HIST_FLOATS / 9, 9, cs);
    else CK(cudaMemcpyAsync(p, arena, kRowPle * 4, cudaMemcpyDeviceToDevice, cs));
    CK(cudaGetLastError());
}
}  // namespace fle_basalt

FLE_BASALT_EXPORT int fle_basalt_shadow_handover(fle_basalt_ctx* ctx, const fle_basalt_cells* cells) {
    if (ctx == nullptr || ctx->w == nullptr || cells == nullptr || cells->pos < 0) return FLE_BASALT_E_ARG;
    try {
        fenster_weg(ctx);
        // S5: the cache format from the row strides: f16 (K/V 1024, indexer 512 bytes) or q8_0 (544, 272), the same for both
        const int64_t kv_f16 = (int64_t) NKV * HD * 2, kv_q8 = (int64_t) NKV * HD / 32 * 34, ix_f16 = (int64_t) 2 * ID * 2, ix_q8 = (int64_t) 2 * ID / 32 * 34;
        const bool cq8 = cells->kv_row_bytes == kv_q8;
        if (!(cells->kv_row_bytes == kv_f16 && cells->idx_row_bytes == ix_f16) && !(cq8 && cells->idx_row_bytes == ix_q8))
            return fail("handover: K/V and indexer cell rows are neither f16 (1024 / 512 bytes) nor q8_0 (544 / 272 bytes): " + std::to_string(cells->kv_row_bytes) + " / " +
                        std::to_string(cells->idx_row_bytes));
        if (ctx->sh == nullptr) {
            size_t f0 = 0, f1 = 0, tot = 0;
            CK(cudaSetDevice(ctx->gpu));
            cudaMemGetInfo(&f0, &tot);
            ctx->sh = make_shadow(ctx, cq8);
            cudaMemGetInfo(&f1, &tot);
            std::fprintf(stderr, "fle-basalt: arena and window buffers for %lld cells (%s): %.1f MiB device memory\n", (long long) ctx->n_cells,
                         cq8 ? "FLE's q8_0 K/V shared, no K/V in the arena" : "int8-64 K/V in the arena", ((double) f0 - (double) f1) / 1048576.0);
        }
        Shadow& s = *ctx->sh;
        CK(cudaSetDevice(s.gpu));
        commit_join(s);   // V2w: a commit still running beside the draft is ordered before the hand-over's writes
        if (cq8 != s.fq8) return fail("handover: the cache format changed since the arena was made");
        if ((cells->rot & ~3) != 0 || (!cq8 && cells->rot != 0)) return fail("handover: unknown K/V rotation " + std::to_string(cells->rot));
        if (s.n_handover > 0 && cells->rot != s.rot) return fail("handover: the K/V rotation changed since the first hand-over");
        s.rot = cells->rot;   // read by the chain (the graphs were captured with it)
        if (cells->pos + 1 > s.max_cells) return fail("handover: position " + std::to_string(cells->pos) + " exceeds the arena (" + std::to_string(s.max_cells) + " cells)");
        const double t0 = now_ms();
        const int pos = cells->pos;
        const Weights& W = *s.W;
        for (int il = 0; il < NL; ++il) {
            if (!W.layers[il].qsa) {
                if (cells->s[il] == nullptr || cells->r[il] == nullptr) return fail("handover: GDN row missing, layer " + std::to_string(il));
                float* st = s.gdn + GDN_FLOATS * s.gi[il];
                if (pos == 0) {   // prefill stage 1b, a prompt from position 0: the state of no token (FLE zeroes a new sequence's row inside its graph; the row may hold an old one)
                    CK(cudaMemsetAsync(st, 0, GDN_FLOATS * 4, s.cs));
                    continue;
                }
                k_gdn_transpose((const float*) cells->s[il], st, s.cs);
                if (cells->replay) k_hist_from_replay(cells->r[il], st + GDN_S_FLOATS, C, 3, s.cs);
                else CK(cudaMemcpyAsync(st + GDN_S_FLOATS, cells->r[il], (size_t) C * 3 * 4, cudaMemcpyDeviceToDevice, s.cs));
            } else {
                if (cells->k[il] == nullptr || cells->v[il] == nullptr || cells->idx[il] == nullptr) return fail("handover: QSA cells missing, layer " + std::to_string(il));
                Qst& q = s.q[il];
                if (!s.fq8) k_kv_to_q8(cells->k[il], cells->v[il], pos, q.k_q, q.v_q, q.k_scale, q.v_scale, q.page_table, s.cs);   // S5: q8_0 is read in place
                // indexer state is rebuilt from the raw keys of cells 0..pos-1
                CK(cudaMemsetAsync(q.idx_tail, 0, 3 * ID * 4, s.cs));
                CK(cudaMemsetAsync(q.idx_dead, 0, ID * 4, s.cs));
                CK(cudaMemsetAsync(q.idx_pooled, 0, (size_t) (s.max_cells / 4 + 2) * ID * 4, s.cs));
                CK(cudaMemsetAsync(q.idx_block_pos, 0, 16, s.cs));
                if (pos > 0) {
                    if (s.fq8) fle_basalt_q8::idx_raw_q8(cells->idx[il], cells->idx_row_bytes, s.raw32, pos, s.cs);
                    else k_idx_raw(cells->idx[il], cells->idx_row_bytes / 2, s.raw32, pos, s.cs);
                    const K::QsaIndexerBuffers ib{q.idx_tail, q.idx_dead, q.idx_pooled, ID, q.idx_block_pos};
                    K::native_qsa_indexer_append_batch(s.raw32, pos, 0, 0, W.layers[il].ik_norm, EPS, ib, s.S, s.max_cells, K::rope_scaling(), s.cs);
                }
            }
        }
        if (cells->ple_hist == nullptr) return fail("handover: PLE history missing");
        if (pos == 0) CK(cudaMemsetAsync(s.ple_hist, 0, PLE_HIST_FLOATS * 4, s.cs));   // stage 1b: see the GDN rows above
        else if (cells->replay) k_hist_from_replay(cells->ple_hist, s.ple_hist, PLE_HIST_FLOATS / 9, 9, s.cs);
        else CK(cudaMemcpyAsync(s.ple_hist, cells->ple_hist, PLE_HIST_FLOATS * 4, cudaMemcpyDeviceToDevice, s.cs));
        CK(cudaStreamSynchronize(s.cs));
        CK(cudaGetLastError());
        s.valid_pos = pos;
        s.win_rows = 0;
        s.fc = *cells;
        ++s.n_handover;
        s.ms_handover += now_ms() - t0;
        if (!s.fq8 && pos >= 8 && std::getenv("FLE_BASALT_CHECKPOOL") != nullptr && s.n_handover <= 3) pool_diag(s, *cells, pos);
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        return fail(std::string("handover: ") + e.what());
    }
}

namespace {

// One decode step T = 1.  replace == false: S2a shadow (logits to the host buffer, the arena is spent afterwards).  replace == true: S2b (the arena stays valid for pos + 1,
// the logits go to a device pointer when given, FLE's f16 cells are written as well).
int do_step(fle_basalt_ctx* ctx, fle_basalt_step_args* a, bool replace) {
    if (ctx == nullptr || ctx->sh == nullptr || a == nullptr || a->embd == nullptr || a->ple_embd == nullptr) return FLE_BASALT_E_ARG;
    if (a->logits == nullptr && a->logits_dev == nullptr && !replace) return FLE_BASALT_E_ARG;
    try {
        Shadow& s = *ctx->sh;
        CK(cudaSetDevice(s.gpu));
        fenster_weg(ctx);
        commit_join(s);   // V2w
        if (a->pos != s.valid_pos) return fail("step: the arena holds the state for position " + std::to_string(s.valid_pos) + ", not " + std::to_string(a->pos));
        if (a->n_vocab != VOCAB) return fail("step: n_vocab " + std::to_string(a->n_vocab) + " != 248320");
        if (!replace && s.fq8) return fail("step: the shadow step needs f16 caches (with FLE's q8_0 cache it would write FLE's cells)");
        if (replace && (a->pos + 1 > s.max_cells)) return fail("step: position " + std::to_string(a->pos) + " exceeds the arena");
        if (replace && a->logits_dev != nullptr && a->logits_dev != s.dev_checked) {
            cudaPointerAttributes at{};
            CK(cudaPointerGetAttributes(&at, a->logits_dev));
            if (at.type != cudaMemoryTypeDevice || at.device != s.gpu) return fail("step: logits_dev is not device memory of the library's GPU");
            s.dev_checked = a->logits_dev;
        }
        const double t0 = now_ms();
        // step rows (T = 1): the position of the token (host vectors are members, the copies from pageable memory are staged before the call returns)
        std::fill(s.hs.begin(), s.hs.end(), 0);
        std::fill(s.hp.begin(), s.hp.end(), 0);
        K::qsa_step_fill(s.hs.data(), a->pos, s.S);
        for (int h = 0; h < NH; ++h) s.hp[(size_t) h] = a->pos;
        for (int h = 0; h < NKV; ++h) s.hp[(size_t) MT * NH + h] = a->pos;
        for (int h = 0; h < IQ; ++h) s.hp[(size_t) MT * (NH + NKV) + h] = a->pos;
        CK(cudaMemcpyAsync(s.step, s.hs.data(), s.hs.size() * 4, cudaMemcpyHostToDevice, s.cs));
        CK(cudaMemcpyAsync(s.pos, s.hp.data(), s.hp.size() * 4, cudaMemcpyHostToDevice, s.cs));
        CK(cudaMemcpyAsync(s.emb, a->embd, N * 4, cudaMemcpyHostToDevice, s.cs));
        CK(cudaMemcpyAsync(s.ple_emb, a->ple_embd, N * 4, cudaMemcpyHostToDevice, s.cs));
        CK(cudaStreamSynchronize(s.cs));   // the host rows (embd, ple_embd) belong to the caller: pinned or not, they are free after this call
        if (s.win_rows != 0) return fail("step: an uncommitted window is open");
        s.dbl = replace;
        s.cur_pos = a->pos;
        s.T = 1;
        s.h_pos0[0] = a->pos;
        s.h_pos0[1] = 0;
        CK(cudaMemcpyAsync(s.d_pos0, s.h_pos0.data(), 8, cudaMemcpyHostToDevice, s.cs));
        if (s.prompt != nullptr) prompt_banks_return(*s.prompt);   // FLE_BASALT_PROMPT_LEIHE: the slots a prompt borrowed hold their experts again
        stage_mirror(*ctx->w, s.cs);   // Marble MoE: FLE's slot maps, if its own graph changed them
        CK(s.vh.set_keep(0, s.cs));    // whole rows
        run_step(s);
        s.dbl = false;
        if (replace && a->logits_dev != nullptr) CK(cudaMemcpyAsync(a->logits_dev, s.head_logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToDevice, s.cs));
        else if (a->logits != nullptr) CK(cudaMemcpyAsync(a->logits, s.head_logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost, s.cs));
        CK(cudaStreamSynchronize(s.cs));
        CK(cudaGetLastError());
        uint32_t perr = 0;
        CK(cudaMemcpy(&perr, s.plan_err, 4, cudaMemcpyDeviceToHost));
        a->plan_err = (int32_t) perr;
        if (stage_report(*ctx->w) != 0 && a->plan_err == 0) a->plan_err = 2;   // Marble MoE: a miss found no slot
        if (replace && !s.fq8 && s.n_step < 3 && std::getenv("FLE_BASALT_CHECKKV") != nullptr) {
            // the double write against Basalt's own int8 row of the same position: FLE's f16 cell must equal the dequantized pool row up to the int8 rounding (< 1 %)
            for (int il : {3, 39}) {
                const Qst& q = s.q[il];
                const int pg = a->pos / 4, ps = a->pos % 4;
                std::vector<__half> fk(512), fv(512);
                CK(cudaMemcpy(fk.data(), (const char*) s.fc.k[il] + (size_t) a->pos * (size_t) s.fc.kv_row_bytes, 1024, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(fv.data(), (const char*) s.fc.v[il] + (size_t) a->pos * (size_t) s.fc.kv_row_bytes, 1024, cudaMemcpyDeviceToHost));
                double dk = 0, nk = 0, dv = 0, nv = 0;
                for (int h = 0; h < NKV; ++h) {
                    const size_t row = ((size_t) pg * NKV + h) * 4 + ps;
                    std::vector<int8_t> kq(256), vq(256);
                    uint16_t ksc[4], vsc[4];
                    CK(cudaMemcpy(kq.data(), q.k_q + row * 256, 256, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(vq.data(), q.v_q + row * 256, 256, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(ksc, q.k_scale + row * 4, 8, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(vsc, q.v_scale + row * 4, 8, cudaMemcpyDeviceToHost));
                    for (int e = 0; e < 256; ++e) {
                        const float kd = (float) kq[e] * __half2float(__ushort_as_half(ksc[e / 64])), vd = (float) vq[e] * __half2float(__ushort_as_half(vsc[e / 64]));
                        const float kf = __half2float(fk[h * 256 + e]), vf = __half2float(fv[h * 256 + e]);
                        dk += (double) (kd - kf) * (kd - kf); nk += (double) kf * kf;
                        dv += (double) (vd - vf) * (vd - vf); nv += (double) vf * vf;
                    }
                }
                std::fprintf(stderr, "fle-basalt: double-write check at position %d, layer %d: FLE f16 cell vs Basalt int8 row: K rel. L2 %.3e, V rel. L2 %.3e\n", a->pos, il,
                             std::sqrt(dk / std::max(nk, 1e-30)), std::sqrt(dv / std::max(nv, 1e-30)));
            }
        }
        s.valid_pos = replace ? a->pos + 1 : -1;   // replace: the arena holds the state after this token; shadow: it holds Basalt's own step, the next one needs a new hand-over
        ++s.n_step;
        a->ms_step = now_ms() - t0;
        s.ms_step += a->ms_step;
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        if (ctx->sh) ctx->sh->valid_pos = -1;
        return fail(std::string("step: ") + e.what());
    }
}

}  // namespace

FLE_BASALT_EXPORT int fle_basalt_shadow_step(fle_basalt_ctx* ctx, fle_basalt_step_args* a) { return do_step(ctx, a, false); }
FLE_BASALT_EXPORT int fle_basalt_replace_step(fle_basalt_ctx* ctx, fle_basalt_step_args* a) { return do_step(ctx, a, true); }

// S2b write-back: Basalt's arena -> FLE's recurrent row (GDN state transposed back, conv history, PLE history of layer 1).  K/V and the indexer need nothing:
// FLE's f16 cells were written at every step.  Afterwards FLE owns the state again and the arena is no longer valid.
FLE_BASALT_EXPORT int fle_basalt_replace_writeback(fle_basalt_ctx* ctx, const fle_basalt_cells* cells) {
    if (ctx == nullptr || ctx->sh == nullptr || cells == nullptr) return FLE_BASALT_E_ARG;
    try {
        Shadow& s = *ctx->sh;
        CK(cudaSetDevice(s.gpu));
        fenster_weg(ctx);
        commit_join(s);   // V2w: the write-back reads the committed state
        if (s.valid_pos < 0) return fail("write-back: the arena holds no state");
        if (s.win_rows != 0) return fail("write-back: an uncommitted window is open (commit first)");
        const double t0 = now_ms();
        const Weights& W = *s.W;
        for (int il = 0; il < NL; ++il) {
            if (W.layers[il].qsa) continue;
            if (cells->s[il] == nullptr || cells->r[il] == nullptr) return fail("write-back: GDN row missing, layer " + std::to_string(il));
            const float* st = s.gdn + GDN_FLOATS * s.gi[il];
            k_gdn_untranspose(st, (float*) cells->s[il], s.cs);
            if (cells->replay) k_hist_to_replay(st + GDN_S_FLOATS, (void*) cells->r[il], C, 3, s.cs);
            else CK(cudaMemcpyAsync((void*) cells->r[il], st + GDN_S_FLOATS, (size_t) C * 3 * 4, cudaMemcpyDeviceToDevice, s.cs));
        }
        if (cells->ple_hist == nullptr) return fail("write-back: PLE history missing");
        if (cells->replay) k_hist_to_replay(s.ple_hist, (void*) cells->ple_hist, PLE_HIST_FLOATS / 9, 9, s.cs);
        else CK(cudaMemcpyAsync((void*) cells->ple_hist, s.ple_hist, PLE_HIST_FLOATS * 4, cudaMemcpyDeviceToDevice, s.cs));
        CK(cudaStreamSynchronize(s.cs));
        CK(cudaGetLastError());
        s.valid_pos = -1;
        ++s.n_writeback;
        s.ms_writeback += now_ms() - t0;
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        return fail(std::string("write-back: ") + e.what());
    }
}

// ---- FLE_BASALT_FRUEH: a window that was launched before FLE asked for it
namespace {
void ereignis_warten(cudaEvent_t e) {   // spins, as the stream's own wait does
    cudaError_t q;
    while ((q = cudaEventQuery(e)) == cudaErrorNotReady) {}
    CK(q);
}

// where the bundled head's words of T rows go (the segments of fle_basalt_window_run)
KopfArgs fenster_kopf(const Shadow& s, int T) {
    const int32_t w_step = (int32_t) s.hs.size(), w_pos = (int32_t) s.hp.size(), w_rows = T * N;
    KopfArgs k{};
    k.seg[0] = KopfSeg{(void*) s.step, 0, w_step};
    k.seg[1] = KopfSeg{(void*) s.pos, w_step, w_pos};
    k.seg[2] = KopfSeg{(void*) s.emb, w_step + w_pos, w_rows};
    k.seg[3] = KopfSeg{(void*) s.ple_emb, w_step + w_pos + w_rows, w_rows};
    k.seg[4] = KopfSeg{(void*) s.d_pos0, w_step + w_pos + 2 * w_rows, 2};
    return k;
}

// is the launched window the one FLE asks for now?  Position, shape, targets, and the rows themselves, bit for bit (they lie in the pinned staging until the window is taken)
bool fenster_passt(const Shadow& s, const fle_basalt_window_step_args& a) {
    const fle_basalt_window_step_args& b = s.fr.a;
    if (a.pos != b.pos || a.n_rows != b.n_rows || a.n_out0 != 0 || a.n_cand != b.n_cand || a.kopf != b.kopf || a.n_logits != 0) return false;
    for (int j = 0; j < a.n_rows; ++j)
        if (a.h_rows[0][j] != b.h_rows[0][j] || a.h_rows[1][j] != b.h_rows[1][j]) return false;
    const size_t o = s.hs.size() + s.hp.size(), n = (size_t) a.n_rows * N;
    return std::memcmp(s.kopf_host + o, a.embd, n * 4) == 0 && std::memcmp(s.kopf_host + o + n, a.ple_embd, n * 4) == 0;
}

// drops a launched window: the state goes back to its first position (commit of no row, as after a wait_abort); the draft layer's rows behind it count for nothing
void fenster_weg(fle_basalt_ctx* ctx) {
    if (ctx == nullptr || ctx->sh == nullptr || !ctx->sh->fr.offen) return;
    Shadow& s = *ctx->sh;
    CK(cudaSetDevice(s.gpu));
    s.fr.offen = s.fr.dahinter = s.fr.gabel_da = false;
    s.fr.stufe = 0;
    CK(cudaDeviceSynchronize());
    if (K::wait_abort_code()) K::wait_abort_clear();   // a window that is thrown away may have failed
    s.win_rows = s.fr.a.n_rows;
    s.win_pos0 = s.fr.a.pos;
    const bool neben = s.commit_neben;
    s.commit_neben = false;
    const int rc = fle_basalt_window_commit(ctx, 0);
    s.commit_neben = neben;
    if (rc != FLE_BASALT_OK) throw std::runtime_error("dropping a launched window failed");
    --s.n_commit;   // no commit of a window
    --s.n_commit_partial;
    s.vh.rows = 0;
    ++s.fr.n_weg;
}
}  // namespace

// ---------------------------------------------------------------------------------------------------------------- S4: windows (the verification window of the MTP draft)
// fle_basalt_window_run: n_rows = 1..8 rows of ONE sequence from the arena's valid position.  n_rows = 1 is the in-place step of S2b.  n_rows > 1 is a window:
// GDN state / conv history / PLE history are NOT advanced (the window rows are kept per layer), K/V pools, the indexer (with its tail snapshot) and FLE's f16 cells are written
// for every row, logits and h rows come out for the rows n_out0 .. n_rows-1.  The window stays open until fle_basalt_window_commit(n_keep) replays the first n_keep rows into the state.
FLE_BASALT_EXPORT int fle_basalt_window_run(fle_basalt_ctx* ctx, fle_basalt_window_step_args* a) {
    if (ctx != nullptr && ctx->sh != nullptr && a != nullptr && a->frueh == 2) {
        try {
            fenster_weg(ctx);
            return FLE_BASALT_OK;
        } catch (const std::exception& e) {
            ctx->sh->valid_pos = -1; ctx->sh->win_rows = 0;
            return fail(std::string("window: ") + e.what());
        }
    }
    if (ctx == nullptr || ctx->sh == nullptr || a == nullptr || a->embd == nullptr || a->ple_embd == nullptr || a->n_logits < -1 ||
        (a->logits_dev == nullptr && a->n_logits != -1 && a->frueh != 1)) return FLE_BASALT_E_ARG;
    try {
        Shadow& s = *ctx->sh;
        CK(cudaSetDevice(s.gpu));
        const bool weiter = s.fr.offen && a->frueh == 0 && fenster_passt(s, *a);   // FLE_BASALT_FRUEH: this window is under way
        if (s.fr.offen && !weiter) {
            ++s.fr.n_anders;   // FLE wants other rows than the drafter foresaw: a whole window for nothing
            fenster_weg(ctx);
        }
        const int T = a->n_rows;
        if (a->frueh == 1 && !(T > 1 && T <= MT && a->n_out0 == 0 && a->n_logits == 0 && a->n_cand > 0 && a->kopf == 1 && s.kopf_host != nullptr && s.kand_host != nullptr &&
                               s.vh.planes != nullptr && !s.vh.aus && s.use_graph && s.gstate[T] == 2 && s.fr.n_anders <= 3 + s.fr.n_fenster / 100))
            return fail_code(FLE_BASALT_E_NOT_IMPL, "window: not a shape that can be launched ahead");
        if (T < 1 || T > MT || a->n_out0 < 0 || a->n_out0 >= T) return FLE_BASALT_E_ARG;
        if (a->pos != s.valid_pos) return fail("window: the arena holds the state for position " + std::to_string(s.valid_pos) + ", not " + std::to_string(a->pos));
        if (s.win_rows != 0) return fail("window: the previous window is not committed");
        if (a->n_vocab != VOCAB) return fail("window: n_vocab " + std::to_string(a->n_vocab) + " != 248320");
        if (a->pos + T > s.max_cells) return fail("window: position " + std::to_string(a->pos) + " + " + std::to_string(T) + " exceeds the arena");
        if (a->logits_dev != nullptr && a->logits_dev != s.dev_checked) {
            cudaPointerAttributes at{};
            CK(cudaPointerGetAttributes(&at, a->logits_dev));
            if (at.type != cudaMemoryTypeDevice || at.device != s.gpu) return fail("window: logits_dev is not device memory of the library's GPU");
            s.dev_checked = a->logits_dev;
        }
        // V2f: candidate lists (n_cand) and the bundled head (kopf); both 0 = the window as in API 8
        a->cand = nullptr;
        a->cand_stride = 0;
        if (a->n_cand < 0 || a->n_cand > KAND_MAX || (a->kopf != 0 && a->kopf != 1) || (a->n_cand > 0 && a->n_logits != 0)) return FLE_BASALT_E_ARG;
        constexpr int kand_nb = (VOCAB + KAND_CH - 1) / KAND_CH;
        static_assert(kand_nb <= KAND_NB_MAX, "pass 2 of the candidate lists holds at most KAND_NB_MAX block lists");
        const int kand_k = a->n_cand;
        if (kand_k > 0 && s.kand_out == nullptr) {
            s.kand_part = dalloc_zero<unsigned long long>((size_t) MT * KAND_NB_MAX * KAND_MAX);
            s.kand_nan = dalloc_zero<int32_t>(MT);
            s.kand_out = dalloc_zero<int32_t>((size_t) MT * KAND_STRIDE);
            CK(cudaHostAlloc((void**) &s.kand_host, (size_t) MT * KAND_STRIDE * 4, cudaHostAllocDefault));
        }
        if (kand_k > 0 && !s.vh.tried && s.vh.make(ctx->w->head.t_out, ctx->w->head.w, VOCAB, s.cs)) {   // FLE_BASALT_VHEAD: the graphs captured so far hold the plain head
            CK(cudaDeviceSynchronize());
            for (auto& g : s.gexec) { if (g) cudaGraphExecDestroy(g); g = nullptr; }
            for (int& st : s.gstate) st = st < 0 ? st : 0;
        }
        const bool kopf = a->kopf == 1;
        if (kopf && s.kopf_host == nullptr) {
            s.kopf_words = s.hs.size() + s.hp.size() + 2 * (size_t) MT * N + 2;
            CK(cudaHostAlloc((void**) &s.kopf_host, (s.kopf_words + 4) * 4, cudaHostAllocDefault));   // + the plan word read back after the chain
            s.kopf_dev = dalloc_zero<uint32_t>(s.kopf_words);
        }
        const double t0 = weiter ? s.fr.t0 : now_ms();
        if (!weiter) {   // (its launch ends at the wait of the first attempt below)
        s.fr.dahinter = s.fr.gabel_da = false;
        s.fr.stufe = 0;
        commit_join(s);   // V2w: the commit of the previous window (beside the draft) comes before this chain (the device wait below covers it too)
        // every earlier kernel of the process (FLE's contexts, the draft) is done: mid_chain / hc_fused need all CTAs resident at once
        // (FLE_BASALT_FRUEH: launched ahead, the window follows the draft chain of this library on cs and the commit through commit_join; FLE's contexts computed nothing since)
        if (a->frueh != 1) CK(cudaDeviceSynchronize());
        s.ms_wsync += now_ms() - t0;
        std::fill(s.hs.begin(), s.hs.end(), 0);
        std::fill(s.hp.begin(), s.hp.end(), 0);
        for (int t = 0; t < T; ++t) {
            K::qsa_step_fill(s.hs.data() + (size_t) t * K::kStepCount, a->pos + t, s.S);
            for (int h = 0; h < NH; ++h) s.hp[(size_t) t * NH + h] = a->pos + t;
            for (int h = 0; h < NKV; ++h) s.hp[(size_t) MT * NH + (size_t) t * NKV + h] = a->pos + t;
            for (int h = 0; h < IQ; ++h) s.hp[(size_t) MT * (NH + NKV) + (size_t) t * IQ + h] = a->pos + t;
        }
        if (kopf) {
            // V2f bundled head: the same words as the four uploads below plus the position word, staged on the host (pinned, the library's own) and sent in ONE copy; a scatter
            // kernel puts them where the four copies would.  The caller's rows are copied here on the host, so no wait is needed before the launch (the staging is only reused
            // by the next window_run, which starts after this one returned).  The first runs of a row count (plain run, graph capture) keep the old wait.
            const size_t w_step = s.hs.size(), w_pos = s.hp.size(), w_rows = (size_t) T * N;
            const size_t o_pos = w_step, o_emb = o_pos + w_pos, o_ple = o_emb + w_rows, o_p0 = o_ple + w_rows, used = o_p0 + 2;
            uint32_t* h = s.kopf_host;
            std::memcpy(h, s.hs.data(), w_step * 4);
            std::memcpy(h + o_pos, s.hp.data(), w_pos * 4);
            std::memcpy(h + o_emb, a->embd, w_rows * 4);
            std::memcpy(h + o_ple, a->ple_embd, w_rows * 4);
            h[o_p0] = (uint32_t) a->pos;
            h[o_p0 + 1] = (uint32_t) a->n_out0;
            CK(cudaMemcpyAsync(s.kopf_dev, h, used * 4, cudaMemcpyHostToDevice, s.cs));
            KopfArgs ka{};
            ka.seg[0] = KopfSeg{(void*) s.step, 0, (int32_t) w_step};
            ka.seg[1] = KopfSeg{(void*) s.pos, (int32_t) o_pos, (int32_t) w_pos};
            ka.seg[2] = KopfSeg{(void*) s.emb, (int32_t) o_emb, (int32_t) w_rows};
            ka.seg[3] = KopfSeg{(void*) s.ple_emb, (int32_t) o_ple, (int32_t) w_rows};
            ka.seg[4] = KopfSeg{(void*) s.d_pos0, (int32_t) o_p0, 2};
            kopf_scatter_kernel<<<dim3(8, 5), 256, 0, s.cs>>>(s.kopf_dev, ka);
            CK(cudaGetLastError());
            if (T > 1) CK(cudaMemcpyAsync(s.ple_hist0, s.ple_hist, PLE_HIST_FLOATS * 4, cudaMemcpyDeviceToDevice, s.cs));
            ++s.n_kopf;   // the wait before a plain run or a capture follows right before the chain (below)
        } else {
        CK(cudaMemcpyAsync(s.step, s.hs.data(), s.hs.size() * 4, cudaMemcpyHostToDevice, s.cs));
        CK(cudaMemcpyAsync(s.pos, s.hp.data(), s.hp.size() * 4, cudaMemcpyHostToDevice, s.cs));
        CK(cudaMemcpyAsync(s.emb, a->embd, (size_t) T * N * 4, cudaMemcpyHostToDevice, s.cs));
        CK(cudaMemcpyAsync(s.ple_emb, a->ple_embd, (size_t) T * N * 4, cudaMemcpyHostToDevice, s.cs));
        if (T > 1) CK(cudaMemcpyAsync(s.ple_hist0, s.ple_hist, PLE_HIST_FLOATS * 4, cudaMemcpyDeviceToDevice, s.cs));
        CK(cudaStreamSynchronize(s.cs));
        }
        s.dbl = true;
        s.cur_pos = a->pos;
        s.T = T;
        // test aid: FLE_BASALT_TEST_HOG=<ms> before run number _AT (default 0, runs = windows + T = 1 steps + wait_aborts), again every _EVERY runs; T = 1 steps only with _T1=1
        const long long hog_run = (long long) (s.n_window + s.n_step + s.n_wait);
        const long long hog_at = std::getenv("FLE_BASALT_TEST_HOG_AT") != nullptr ? std::atoll(std::getenv("FLE_BASALT_TEST_HOG_AT")) : 0;
        const long long hog_every = std::getenv("FLE_BASALT_TEST_HOG_EVERY") != nullptr ? std::atoll(std::getenv("FLE_BASALT_TEST_HOG_EVERY")) : 0;
        if (std::getenv("FLE_BASALT_TEST_HOG") != nullptr && (T > 1 || std::getenv("FLE_BASALT_TEST_HOG_T1") != nullptr) &&
            (hog_run == hog_at || (hog_every > 0 && hog_run > hog_at && (hog_run - hog_at) % hog_every == 0))) {
            const double hog_ms = std::atof(std::getenv("FLE_BASALT_TEST_HOG"));
            const int n_hog = std::getenv("FLE_BASALT_TEST_HOG_SMS") != nullptr ? std::atoi(std::getenv("FLE_BASALT_TEST_HOG_SMS")) : 20;
            cudaStream_t hs_ = nullptr;
            CK(cudaStreamCreateWithFlags(&hs_, cudaStreamNonBlocking));
            CK(cudaFuncSetAttribute(hog_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304));
            hog_kernel<<<n_hog, 1024, 98304, hs_>>>((unsigned long long) (hog_ms * 1.0e6));
            CK(cudaGetLastError());
            CK(cudaStreamDestroy(hs_));   // released once the kernel is done
            std::fprintf(stderr, "fle-basalt: TEST: a kernel holds %d SMs for %.0f ms, run %lld (T = %d) starts now\n", n_hog, hog_ms, hog_run, T);
        }
        }
        // S6: a window that hits a wait_abort (a CTA got no SM within the bound) is rolled back with the commit path (n_keep = 0: indexer from the tail snapshots, PLE history
        // from ple_hist0; GDN state and conv history are not advanced by a window) and run again once the device is idle, up to FLE_BASALT_WAIT_RETRY times (default 3).
        // The rerun is the same deterministic chain, so its rows are bit-identical to an undisturbed run.  A T = 1 step advances the state in place: a wait_abort there stays fatal.
        static const int max_retry = std::getenv("FLE_BASALT_WAIT_RETRY") != nullptr ? std::max(0, std::atoi(std::getenv("FLE_BASALT_WAIT_RETRY"))) : 3;
        // Marble MoE: FLE's slot maps, if its own graph changed them (outside the graph; a rerun after wait_abort finds its staged experts as hits)
        if (!weiter) {
        if (s.prompt != nullptr) prompt_banks_return(*s.prompt);   // FLE_BASALT_PROMPT_LEIHE, as above
        stage_mirror(*ctx->w, s.cs);
        CK(s.vh.set_keep(kand_k, s.cs));
        }
        s.fr.offen = false;
        for (int attempt = 0;; ++attempt) {
        if (!(weiter && attempt == 0)) {
        if (attempt > 0 && s.fr.dahinter) {   // the draft layer behind the first attempt used the window's scratch rows: place them once more
            kopf_scatter_kernel<<<dim3(8, 5), 256, 0, s.cs>>>(s.kopf_dev, fenster_kopf(s, T));
            CK(cudaGetLastError());
        }
        s.dbl = true;
        s.T = T;
        const double t_launch0 = now_ms();
        s.h_pos0[0] = a->pos;
        s.h_pos0[1] = a->n_out0;   // the double write skips the rows before it (FLE's own cells of the pending rows stay)
        if (!kopf || attempt > 0) CK(cudaMemcpyAsync(s.d_pos0, s.h_pos0.data(), 8, cudaMemcpyHostToDevice, s.cs));   // V2f: in the bundled head of the first attempt
        CK(cudaEventRecord(s.ev_t0, s.cs));
        {
            // the chain as a CUDA graph per row count: the first window of a row count runs plain (lazy module loads), the second one is captured and launched, later ones launch the graph.  The pointers
            // of FLE's caches are baked into the graph: a change of them drops all graphs.  A failed capture switches that row count back to the plain launch for good.
            const void* sig[6] = {s.fc.k[3], s.fc.v[3], s.fc.idx[3], s.fc.k[39], s.fc.idx[39], (const void*) (intptr_t) s.fc.kv_row_bytes};
            if (std::memcmp(sig, s.gsig, sizeof(sig)) != 0) {
                for (auto& g : s.gexec) { if (g) cudaGraphExecDestroy(g); g = nullptr; }
                for (int& st : s.gstate) st = st < 0 ? st : 0;
                std::memcpy(s.gsig, sig, sizeof(sig));
            }
            if (kopf && !(s.use_graph && s.gstate[T] == 2)) CK(cudaStreamSynchronize(s.cs));   // V2f: a plain run or a capture starts on an idle stream as before
            if (s.use_graph && s.gstate[T] == 2) {
                CK(cudaGraphLaunch(s.gexec[T], s.cs));
                ++s.n_graph_launch;
                if (attempt == 0 && s.fr.t_kette > 0) s.fr.luecke(s.fr.ms_nach, s.fr.n_nach, now_ms() - s.fr.t_kette);
                s.fr.t_kette = 0;
            } else if (s.use_graph && s.gstate[T] == 1) {
                bool ok = false;
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(s.cs, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    bool run_ok = true;
                    try {
                        run_step(s);
                    } catch (const std::exception&) {
                        run_ok = false;
                    }
                    const cudaError_t e = cudaStreamEndCapture(s.cs, &g);
                    if (run_ok && e == cudaSuccess && g != nullptr && cudaGraphInstantiateWithFlags(&s.gexec[T], g, cudaGraphInstantiateFlagUseNodePriority) == cudaSuccess) ok = true;
                    if (g != nullptr) cudaGraphDestroy(g);
                }
                cudaGetLastError();   // clear a failed capture
                if (ok) {
                    s.gstate[T] = 2;
                    ++s.n_graph_capture;
                    CK(cudaGraphLaunch(s.gexec[T], s.cs));
                } else {
                    std::fprintf(stderr, "fle-basalt: CUDA graph capture of the %d-row chain failed; this row count runs plain\n", T);
                    s.gstate[T] = -1;
                    CK(cudaStreamSynchronize(s.cs));
                    run_step(s);
                }
            } else {
                run_step(s);
                if (s.use_graph && s.gstate[T] == 0) s.gstate[T] = 1;
            }
        }
        CK(cudaEventRecord(s.ev_t1, s.cs));
        s.ms_launch += now_ms() - t_launch0;   // host time to enqueue the whole chain
        s.dbl = false;
        s.T = 1;
        const int n_out = T - a->n_out0;
        // S0 (prompt): n_logits > 0 = only the last rows, -1 = none; 0 = all output rows (T - n_lg = n_out0)
        const int n_lg = a->n_logits == 0 ? n_out : (a->n_logits < 0 ? 0 : std::min(a->n_logits, n_out));
        // (with the two-stage head the rows hold upper bounds outside the lists: they go to FLE only on demand, as whole rows, fle_basalt_window_rows)
        if (n_lg > 0 && s.vh.thresholds() == nullptr) CK(cudaMemcpyAsync(a->logits_dev, s.head_logits + (size_t) (T - n_lg) * VOCAB, (size_t) n_lg * VOCAB * 4, cudaMemcpyDeviceToDevice, s.cs));
        for (int j = 0; j < n_out; ++j)
            for (int d = 0; d < 2; ++d)
                if (a->h_rows[d][j] != nullptr) CK(cudaMemcpyAsync(a->h_rows[d][j], s.R + (size_t) (a->n_out0 + j) * D, (size_t) D * 4, cudaMemcpyDeviceToDevice, s.cs));
        if (kand_k > 0) {
            // V2f: the candidate lists of the output rows from the library's own logits rows (the bits FLE's tensor just received), read back into pinned memory
            const float* lg = s.head_logits + (size_t) a->n_out0 * VOCAB;
            if (s.vh.kand() != nullptr) {   // FLE_BASALT_KAND_LISTE: from the exact rows' own list
                kand_liste_kernel<<<(unsigned) n_out, 256, 0, s.cs>>>(lg, VOCAB, kand_k, s.vh.kand(), a->n_out0, s.kand_out);
                CK(cudaGetLastError());
            } else {
            kand_part_kernel<<<dim3((unsigned) kand_nb, (unsigned) n_out), 256, 0, s.cs>>>(lg, VOCAB, kand_k, s.kand_part, s.kand_nan,
                                                                                                s.vh.thresholds() != nullptr ? s.vh.thresholds() + a->n_out0 : nullptr);
            CK(cudaGetLastError());
            kand_final_kernel<<<(unsigned) n_out, 1024, 0, s.cs>>>(lg, VOCAB, kand_nb, kand_k, s.kand_part, s.kand_nan, s.kand_out);
            CK(cudaGetLastError());
            }
            CK(cudaMemcpyAsync(s.kand_host, s.kand_out, (size_t) n_out * KAND_STRIDE * 4, cudaMemcpyDeviceToHost, s.cs));
        }
        if (kopf) CK(cudaMemcpyAsync(s.kopf_host + s.kopf_words, s.plan_err, 4, cudaMemcpyDeviceToHost, s.cs));   // V2f: the plan word rides with this wait (no extra cudaMemcpy below)
        }
        if (a->frueh == 1) {   // launched: the call with the same rows takes it up from here
            CK(cudaGetLastError());
            s.fr.a = *a;
            s.fr.a.embd = s.fr.a.ple_embd = nullptr;
            s.fr.t0 = t0;
            s.fr.offen = true;
            ++s.fr.n_fenster;
            return FLE_BASALT_OK;
        }
        if (weiter && attempt == 0 && s.fr.dahinter) ereignis_warten(s.fr.ev_ende);
        else CK(cudaStreamSynchronize(s.cs));
        CK(cudaGetLastError());
        s.fr.t_fenster = now_ms();
        if (weiter && attempt == 0) ++s.fr.n_genommen;
        {
            float ems = 0;
            if (cudaEventElapsedTime(&ems, s.ev_t0, s.ev_t1) == cudaSuccess) s.ms_gpu += ems;
        }
        // a cross-block wait of mid_chain / hc_fused that ran out of its bound (a CTA could not become resident: another kernel held the SMs) sets the sticky word: never go on with it
        if (const unsigned long long wa = K::wait_abort_code()) {
            const std::string why = K::wait_abort_text(wa);
            K::wait_abort_clear();
            if (T == 1) throw std::runtime_error("wait_abort in a T = 1 step (the state was advanced in place): " + why);
            ++s.n_wait;
            s.fr.stufe = 0;   // FLE_BASALT_FRUEH: what the draft layer made of these rows is void
            s.fr.gabel_da = false;
            s.win_rows = T;   // roll back like a commit with n_keep = 0; valid_pos = a->pos again
            s.win_pos0 = a->pos;
            const bool neben = s.commit_neben;   // V2w: the rollback stays on cs (the device wait follows anyway)
            s.commit_neben = false;
            const int rc = fle_basalt_window_commit(ctx, 0);
            s.commit_neben = neben;
            if (rc != FLE_BASALT_OK) throw std::runtime_error("rollback after wait_abort failed: " + g_err);
            --s.n_commit;   // the rollback is not a commit of a window
            --s.n_commit_partial;
            CK(cudaDeviceSynchronize());   // whatever held the SMs in this process is done
            if (attempt >= max_retry) {
                // the arena is consistent at a->pos (window rolled back): the host may write it back or drop it
                stage_report(*ctx->w);   // Marble MoE: FLE computes this ubatch from its slot maps, they must know the staged experts first
                return fail_code(FLE_BASALT_E_WAIT, "window: wait_abort (" + why + ") in " + std::to_string(attempt + 1) + " attempts, " + std::to_string(T) +
                                                        " rows rolled back, state at position " + std::to_string(a->pos));
            }
            if (s.n_wait <= 8) std::fprintf(stderr, "fle-basalt: wait_abort (%s) in a %d-row window at position %d: rolled back, running it again (attempt %d)\n", why.c_str(), T, a->pos,
                                            attempt + 2);
            ++s.n_retry;
            continue;
        }
        break;
        }   // the attempts
        uint32_t perr = 0;
        if (kopf) perr = s.kopf_host[s.kopf_words];
        else CK(cudaMemcpy(&perr, s.plan_err, 4, cudaMemcpyDeviceToHost));
        a->plan_err = (int32_t) perr;
        if (stage_report(*ctx->w) != 0 && a->plan_err == 0) a->plan_err = 2;   // Marble MoE: a miss found no slot
        if (kand_k > 0) {
            if (s.vh.ausserhalb(s.kand_host[2 * KAND_MAX + 1])) {   // FLE_BASALT_VHEAD: a row outside the screen's margin (rare): the lists once more, from whole rows
                const int n_o = T - a->n_out0;
                K::native_mmvq(ctx->w->head.t_out, ctx->w->head.w, s.vh.xq, s.head_logits, N, VOCAB, T, s.cs);
                kand_part_kernel<<<dim3((unsigned) kand_nb, (unsigned) n_o), 256, 0, s.cs>>>(s.head_logits + (size_t) a->n_out0 * VOCAB, VOCAB, kand_k, s.kand_part, s.kand_nan, nullptr);
                CK(cudaGetLastError());
                kand_final_kernel<<<(unsigned) n_o, 1024, 0, s.cs>>>(s.head_logits + (size_t) a->n_out0 * VOCAB, VOCAB, kand_nb, kand_k, s.kand_part, s.kand_nan, s.kand_out);
                CK(cudaGetLastError());
                CK(cudaMemcpyAsync(s.kand_host, s.kand_out, (size_t) n_o * KAND_STRIDE * 4, cudaMemcpyDeviceToHost, s.cs));
                CK(cudaStreamSynchronize(s.cs));
            }
            a->cand = s.kand_host;
            a->cand_stride = KAND_STRIDE;
            s.n_kand += (uint64_t) (T - a->n_out0);
            if (s.vh.thresholds() != nullptr) {   // whole rows on demand until the next window
                s.vh.rows = T;
                s.vh.out0 = a->n_out0;
                ++s.vh.n_win;
            }
        }
        if (T == 1) {
            s.valid_pos = a->pos + 1;
            ++s.n_step;
        } else {
            s.win_rows = T;
            s.win_pos0 = a->pos;
            ++s.n_window;
        }
        a->ms_step = now_ms() - t0;
        if (T == 1) s.ms_step += a->ms_step; else s.ms_window += a->ms_step;
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        if (ctx->sh) { ctx->sh->valid_pos = -1; ctx->sh->win_rows = 0; ctx->sh->dbl = false; ctx->sh->T = 1; }
        return fail(std::string("window: ") + e.what());
    }
}

// FLE_BASALT_VHEAD: the whole rows of the last window's output rows, by the plain head on the window's kept q8_1 rows (the bits of a window without the two-stage head), into
// logits_dev [rows][n_vocab].  1 = nothing to do: that window wrote whole rows to its logits_dev already.
FLE_BASALT_EXPORT int fle_basalt_window_rows(fle_basalt_ctx* ctx, float* logits_dev) {
    if (ctx == nullptr || ctx->sh == nullptr || logits_dev == nullptr) return FLE_BASALT_E_ARG;
    try {
        Shadow& s = *ctx->sh;
        if (s.vh.rows <= 0) return 1;
        CK(cudaSetDevice(s.gpu));
        const Weights& W = *ctx->w;
        const int T = s.vh.rows, o = s.vh.out0;
        K::native_mmvq(W.head.t_out, W.head.w, s.vh.xq, s.head_logits, N, VOCAB, T, s.cs);
        CK(cudaMemcpyAsync(logits_dev, s.head_logits + (size_t) o * VOCAB, (size_t) (T - o) * VOCAB * 4, cudaMemcpyDeviceToDevice, s.cs));
        CK(cudaStreamSynchronize(s.cs));
        CK(cudaGetLastError());
        ++s.vh.n_whole;
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        return fail(std::string("window rows: ") + e.what());
    }
}

// Commit of the open window with n_keep rows (0..n_rows): GDN state and conv history replayed over the first n_keep rows (all 30 layers in one launch), the indexer restored from
// its tail snapshot and re-appended with the kept rows (one launch), the PLE history of the last kept row.  n_keep = 0 leaves the state as it was before the window.
FLE_BASALT_EXPORT int fle_basalt_window_commit(fle_basalt_ctx* ctx, int32_t n_keep) {
    if (ctx == nullptr || ctx->sh == nullptr) return FLE_BASALT_E_ARG;
    try {
        Shadow& s = *ctx->sh;
        CK(cudaSetDevice(s.gpu));
        if (s.win_rows == 0) return fail("commit: no open window");
        if (n_keep < 0 || n_keep > s.win_rows) return fail("commit: n_keep " + std::to_string(n_keep) + " outside 0.." + std::to_string(s.win_rows));
        const double t0 = now_ms();
        // V2w: with FLE_BASALT_COMMIT_NEBEN the commit forks from cs (it follows the window and whatever else cs holds) onto its own low-priority stream cm; cs does NOT wait for
        // it, so the draft's steps that the host queues next run beside it.  The next entry that touches the committed state joins it (commit_join).  Same launches as on cs.
        cudaStream_t st = s.cs;
        commit_join(s);   // a previous commit still open on cm (never expected: a window lies between two commits) comes first
        if (s.commit_neben && s.cm != nullptr) {
            if (!s.fr.gabel_da) CK(cudaEventRecord(s.ev_cfork, s.cs));   // (FLE_BASALT_FRUEH: recorded at the window's end, in front of the draft layer's rows)
            s.fr.gabel_da = false;
            CK(cudaStreamWaitEvent(s.cm, s.ev_cfork, 0));
            st = s.cm;
        }
        s.hnk[0] = n_keep;
        for (int t = 0; t < MT; ++t) s.hcp[(size_t) t] = t < n_keep ? s.win_pos0 + t : -1;
        CK(cudaMemcpyAsync(s.d_nkeep, s.hnk.data(), 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(s.d_cpos, s.hcp.data(), (size_t) MT * 4, cudaMemcpyHostToDevice, st));
        s.cqa.n_tok = s.win_rows;
        K::gdn_commit_layers(s.cga, st, 32);
        K::native_qsa_indexer_commit_layers(s.cqa, s.S, K::rope_scaling(), st);
        if (n_keep > 0) CK(cudaMemcpyAsync(s.ple_hist, s.ple_snap + (size_t) (n_keep - 1) * PLE_HIST_FLOATS, PLE_HIST_FLOATS * 4, cudaMemcpyDeviceToDevice, st));
        else CK(cudaMemcpyAsync(s.ple_hist, s.ple_hist0, PLE_HIST_FLOATS * 4, cudaMemcpyDeviceToDevice, st));
        if (st != s.cs) {
            CK(cudaEventRecord(s.ev_cjoin, st));
            s.cjoin_open = true;
            ++s.n_commit_neben;
        }
        // no host wait: everything that follows (the next window, the write-back, the digest) runs on the same stream or synchronizes the device; a failure shows at the next synchronization
        CK(cudaGetLastError());
        s.valid_pos = s.win_pos0 + n_keep;
        if (n_keep < s.win_rows) ++s.n_commit_partial;
        s.win_rows = 0;
        ++s.n_commit;
        s.ms_commit += now_ms() - t0;
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        if (ctx->sh) { ctx->sh->valid_pos = -1; ctx->sh->win_rows = 0; }
        return fail(std::string("commit: ") + e.what());
    }
}

// Test aid (FLE_BASALT_DEBUG_STATE): the indexer state of the QSA layers (tail, dead, block_pos, pooled rows 0..nb+1) and the GDN state / conv history / PLE history, as floats, for
// an equality check between "window + commit(n_keep)" and "n_keep single steps".  Host buffer `out` receives the concatenation; returns the number of floats, or a negative error.
FLE_BASALT_EXPORT int64_t fle_basalt_state_digest(fle_basalt_ctx* ctx, float* out, int64_t cap, int32_t n_pos) {
    if (ctx == nullptr || ctx->sh == nullptr || out == nullptr) return FLE_BASALT_E_ARG;
    try {
        Shadow& s = *ctx->sh;
        CK(cudaSetDevice(s.gpu));
        fenster_weg(ctx);
        commit_join(s);   // V2w (the device wait below covers it as well)
        CK(cudaDeviceSynchronize());
        const int nb = n_pos / 4 + 2;
        int64_t o = 0;
        auto get = [&](const float* d, int64_t n) {
            if (o + n > cap) throw std::runtime_error("digest buffer too small");
            CK(cudaMemcpy(out + o, d, (size_t) n * 4, cudaMemcpyDeviceToHost));
            o += n;
        };
        for (int il = 0; il < NL; ++il) {
            if (s.W->layers[il].qsa) {
                const Qst& q = s.q[il];
                get(q.idx_tail, 3 * ID);
                get(q.idx_dead, ID);
                get(q.idx_pooled, (int64_t) nb * ID);
                std::vector<int32_t> bp(4);
                CK(cudaMemcpy(bp.data(), q.idx_block_pos, 16, cudaMemcpyDeviceToHost));
                if (o + 4 > cap) throw std::runtime_error("digest buffer too small");
                for (int i = 0; i < 4; ++i) out[o++] = (float) bp[(size_t) i];
            } else {
                get(s.gdn + GDN_FLOATS * s.gi[il], (int64_t) GDN_FLOATS);
            }
        }
        get(s.ple_hist, PLE_HIST_FLOATS);
        return o;
    } catch (const std::exception& e) {
        return fail(std::string("digest: ") + e.what());
    }
}

// ---------------------------------------------------------------------------------------------------------------- prefill stage 1b: a prompt ubatch over all its rows
// fle_basalt_prompt_run: n_rows rows of ONE sequence from the arena's valid position through the chain of fle_prompt.cu (Basalt v0.10's prompt kernels, the decode
// kernels batched over the rows); the arena advances by n_rows (no window stays open), FLE's q8_0 cells of the rows >= n_out0 are written, the h rows of those rows go to
// the destinations, the logits of the LAST row to logits_dev.  FLE_BASALT_PROMPT_CHECK=<k>: the first k calls run the S0 reference first (the same rows as committed 8-row
// windows of the decode chain, from the same arena state), then restore the arena and compare cells, state, h rows and logits per layer (stderr).
namespace {

PromptIo prompt_io(Shadow& s) {
    PromptIo io;
    io.gdn = s.gdn; io.gdn_floats = GDN_FLOATS; io.gdn_s_floats = GDN_S_FLOATS;
    for (int il = 0; il < NL; ++il) {
        io.gi[il] = s.gi[il];
        if (!s.W->layers[(size_t) il].qsa) continue;
        const Qst& q = s.q[il];
        io.idx_tail[il] = q.idx_tail; io.idx_dead[il] = q.idx_dead; io.idx_pooled[il] = q.idx_pooled; io.idx_block_pos[il] = q.idx_block_pos;
        io.k[il] = s.fc.k[il]; io.v[il] = s.fc.v[il]; io.idx[il] = s.fc.idx[il];
    }
    io.kv_row_bytes = s.fc.kv_row_bytes; io.idx_row_bytes = s.fc.idx_row_bytes; io.rot = s.rot;
    io.ple_hist = s.ple_hist;
    io.max_cells = s.max_cells; io.cap = s.cap; io.S = s.S;
    return io;
}

// the head of one FP32 row (the decode chain's last hc read, then output.weight): logits into s.head_logits row 0 and to dst
void prompt_head(Shadow& s, const float* row, float* dst) {
    const Weights& W = *s.W;
    K::HcFusedArgs h;
    h.n_embd = N; h.T = 1; h.R = const_cast<float*>(row); h.R_out = const_cast<float*>(row); h.apply = false; h.bo_prev = s.moe_out; h.inj_prev = s.inj2;
    h.w_norm = W.head.hc.norm;
    h.w_down = (const uint16_t*) W.head.hc.down.key; h.w_up = (const uint16_t*) W.head.hc.up.key;
    h.eps = EPS; h.lo = s.lo; h.rs = s.rs; h.mixed = s.head_mixed; h.xn = s.xn;
    K::hc_fused_read(h, s.cs);
    K::native_quantize_q8_1(s.head_mixed, s.xq, N, 1, s.cs);
    K::native_mmvq(W.head.t_out, W.head.w, s.xq, s.head_logits, N, VOCAB, 1, s.cs);
    if (dst != nullptr) CK(cudaMemcpyAsync(dst, s.head_logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToDevice, s.cs));
}

// check mode: what a run leaves behind (host copies)
struct PromptShot {
    std::vector<float> dig;                       // fle_basalt_state_digest after the rows
    std::vector<uint8_t> k, v, ix;                // the QSA layers' cells of the output rows, layer by layer
    std::vector<float> h;                         // the output rows' h rows [n_out][8192]
    std::vector<float> logits;                    // the last row's logits
};

void shot_cells(Shadow& s, int64_t p0, int64_t n, PromptShot& o) {
    const size_t kb = (size_t) s.fc.kv_row_bytes, ib = (size_t) s.fc.idx_row_bytes;
    o.k.clear(); o.v.clear(); o.ix.clear();
    for (int il = 0; il < NL; ++il) {
        if (!s.W->layers[(size_t) il].qsa) continue;
        const size_t a = o.k.size(), b = o.ix.size();
        o.k.resize(a + n * kb); o.v.resize(a + n * kb); o.ix.resize(b + n * ib);
        CK(cudaMemcpy(o.k.data() + a, (const char*) s.fc.k[il] + p0 * kb, n * kb, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o.v.data() + a, (const char*) s.fc.v[il] + p0 * kb, n * kb, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(o.ix.data() + b, (const char*) s.fc.idx[il] + p0 * ib, n * ib, cudaMemcpyDeviceToHost));
    }
}

// rel. L2 of q8_0 rows (dequantized) and the share of rows that are byte-identical
void cmp_q8(const uint8_t* a, const uint8_t* b, size_t rows, size_t row_bytes, double& rel, double& same) {
    double d2 = 0, r2 = 0;
    size_t eq = 0;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t* x = a + r * row_bytes;
        const uint8_t* y = b + r * row_bytes;
        if (std::memcmp(x, y, row_bytes) == 0) ++eq;
        for (size_t blk = 0; blk + 34 <= row_bytes; blk += 34) {
            const float dx = __half2float(*reinterpret_cast<const __half*>(x + blk)), dy = __half2float(*reinterpret_cast<const __half*>(y + blk));
            for (int i = 0; i < 32; ++i) {
                const double vx = dx * (int8_t) x[blk + 2 + i], vy = dy * (int8_t) y[blk + 2 + i];
                d2 += (vx - vy) * (vx - vy);
                r2 += vx * vx;
            }
        }
    }
    rel = std::sqrt(d2 / std::max(r2, 1e-30));
    same = rows ? (double) eq / (double) rows : 1.0;
}
double rel_l2(const float* a, const float* b, size_t n) {
    double d2 = 0, r2 = 0;
    for (size_t i = 0; i < n; ++i) {
        d2 += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
        r2 += (double) a[i] * a[i];
    }
    return std::sqrt(d2 / std::max(r2, 1e-30));
}

void prompt_compare(Shadow& s, const PromptShot& A, const PromptShot& B, int64_t pos, int64_t T, int n_out0) {
    const int64_t n_out = T - n_out0;
    const size_t kb = (size_t) s.fc.kv_row_bytes, ib = (size_t) s.fc.idx_row_bytes;
    std::fprintf(stderr, "fle-basalt prompt check %llu: %lld rows at position %lld (%d pending): reference = S0 windows (decode chain), new = stage 1b chain\n",
                 (unsigned long long) s.n_prompt_check, (long long) T, (long long) pos, n_out0);
    // the digest walks the layers in order: QSA tail / dead / pooled / block_pos, GDN state + conv; then the PLE history
    const int64_t nb = (pos + T) / 4 + 2;
    size_t o = 0, qo = 0, io_ = 0;
    std::string line;
    char buf[256];
    for (int il = 0; il < NL; ++il) {
        if (s.W->layers[(size_t) il].qsa) {
            const size_t nt = 3 * ID, nd = ID, np = (size_t) nb * ID;
            const double r_pool = rel_l2(A.dig.data() + o + nt + nd, B.dig.data() + o + nt + nd, np);
            const bool bp = std::memcmp(A.dig.data() + o + nt + nd + np, B.dig.data() + o + nt + nd + np, 16) == 0;
            o += nt + nd + np + 4;
            double rk, sk, rv, sv, rx, sx;
            cmp_q8(A.k.data() + qo, B.k.data() + qo, (size_t) n_out, kb, rk, sk);
            cmp_q8(A.v.data() + qo, B.v.data() + qo, (size_t) n_out, kb, rv, sv);
            cmp_q8(A.ix.data() + io_, B.ix.data() + io_, (size_t) n_out, ib, rx, sx);
            qo += (size_t) n_out * kb;
            io_ += (size_t) n_out * ib;
            std::snprintf(buf, sizeof(buf), "  layer %2d QSA: K %.2e (%.0f%% rows equal), V %.2e (%.0f%%), idx rows %.2e (%.0f%%), pooled state %.2e, block_pos %s\n", il, rk,
                          100 * sk, rv, 100 * sv, rx, 100 * sx, r_pool, bp ? "same" : "DIFFERENT");
        } else {
            const double r_s = rel_l2(A.dig.data() + o, B.dig.data() + o, GDN_S_FLOATS);
            const double r_c = rel_l2(A.dig.data() + o + GDN_S_FLOATS, B.dig.data() + o + GDN_S_FLOATS, GDN_FLOATS - GDN_S_FLOATS);
            o += GDN_FLOATS;
            std::snprintf(buf, sizeof(buf), "  layer %2d GDN: state %.2e, conv history %.2e\n", il, r_s, r_c);
        }
        line += buf;
    }
    const double r_ple = rel_l2(A.dig.data() + o, B.dig.data() + o, PLE_HIST_FLOATS);
    double hw = 0;
    int64_t hw_row = -1;
    for (int64_t j = 0; j < n_out; ++j) {
        const double r = rel_l2(A.h.data() + (size_t) j * D, B.h.data() + (size_t) j * D, D);
        if (r > hw) { hw = r; hw_row = j; }
    }
    const double h_all = rel_l2(A.h.data(), B.h.data(), A.h.size());
    std::snprintf(buf, sizeof(buf), "  PLE history %.2e; h rows %.2e (worst row %lld: %.2e)\n", r_ple, h_all, (long long) hw_row, hw);
    line += buf;
    // the profile over the rows: h rows and the first QSA layer's K cells at a few output rows
    line += "  profile (output row: h, K of the first QSA layer):";
    for (int64_t j : {(int64_t) 0, (int64_t) 1, (int64_t) 2, (int64_t) 3, (int64_t) 7, (int64_t) 15, (int64_t) 63, (int64_t) 255, (int64_t) 1023, n_out / 2, n_out - 2, n_out - 1}) {
        if (j < 0 || j >= n_out) continue;
        double rk = 0, sk = 0;
        cmp_q8(A.k.data() + (size_t) j * kb, B.k.data() + (size_t) j * kb, 1, kb, rk, sk);
        std::snprintf(buf, sizeof(buf), " %lld: %.1e %.1e;", (long long) j, rel_l2(A.h.data() + (size_t) j * D, B.h.data() + (size_t) j * D, D), rk);
        line += buf;
    }
    line += "\n";
    if (!A.logits.empty() && !B.logits.empty()) {
        const std::vector<float>& a = A.logits;
        const std::vector<float>& b = B.logits;
        const size_t ia = (size_t) (std::max_element(a.begin(), a.end()) - a.begin()), ibm = (size_t) (std::max_element(b.begin(), b.end()) - b.begin());
        const double ma = a[ia], mb = b[ibm];
        double za = 0, zb = 0;
        for (size_t i = 0; i < a.size(); ++i) { za += std::exp(a[i] - ma); zb += std::exp(b[i] - mb); }
        double kl = 0, md = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double pa = std::exp(a[i] - ma) / za, la = a[i] - ma - std::log(za), lb = b[i] - mb - std::log(zb);
            kl += pa * (la - lb);
            md = std::max(md, (double) std::fabs(a[i] - b[i]));
        }
        std::snprintf(buf, sizeof(buf), "  last row logits: top-1 %d vs %d (%s), KL %.3e, max |diff| %.3f\n", (int) ia, (int) ibm, ia == ibm ? "same" : "DIFFERENT", kl, md);
        line += buf;
    }
    std::fputs(line.c_str(), stderr);
}

}  // namespace

FLE_BASALT_EXPORT int fle_basalt_caps(void) { return prompt_caps() | FLE_BASALT_CAPS_FRUEH; }

// FLE_BASALT_PROMPT_LEIHE: FLE is about to read the banks of its MoE cache itself: the slots the prompt chain borrowed get their experts back (include/fle_basalt.h)
FLE_BASALT_EXPORT int fle_basalt_banks_return(fle_basalt_ctx* ctx) {
    if (ctx == nullptr) return FLE_BASALT_E_ARG;
    try {
        if (ctx->sh != nullptr && ctx->sh->prompt != nullptr) prompt_banks_return(*ctx->sh->prompt);
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        return fail(std::string("banks_return: ") + e.what());
    }
}

namespace {
// FLE_BASALT_PROMPT_SAVE_CHECK=<k> (check only, slow): before each of the first k calls with states to save the same rows run once CUT at those rows, every state is taken from the
// arena there, as the write-back would; then the arena goes back and the call runs as asked.  prompt_save_check_end compares: the two states of a row, and the states after the last row.
struct SaveCheck {
    std::vector<std::vector<float>> s, r, p;   // [state][layer by layer]
    std::vector<float> dig;
};
void arena_state_host(Shadow& s, bool replay, std::vector<float>& hs, std::vector<float>& hr, std::vector<float>& hp) {
    float* d = nullptr;
    CK(cudaMalloc((void**) &d, (kRowS + kRowR + kRowPle) * 4));
    hs.clear(); hr.clear(); hp.resize(kRowPle);
    for (int il = 0; il < NL; ++il) {
        if (s.W->layers[(size_t) il].qsa) continue;
        state_row_gdn(s.gdn + GDN_FLOATS * s.gi[il], d, d + kRowS, replay, s.cs);
        CK(cudaStreamSynchronize(s.cs));
        const size_t a = hs.size(), b = hr.size();
        hs.resize(a + kRowS); hr.resize(b + kRowR);
        CK(cudaMemcpy(hs.data() + a, d, kRowS * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hr.data() + b, d + kRowS, kRowR * 4, cudaMemcpyDeviceToHost));
    }
    state_row_ple(s.ple_hist, d + kRowS + kRowR, replay, s.cs);
    CK(cudaStreamSynchronize(s.cs));
    CK(cudaMemcpy(hp.data(), d + kRowS + kRowR, kRowPle * 4, cudaMemcpyDeviceToHost));
    cudaFree(d);
}
void prompt_save_check_begin(fle_basalt_ctx* ctx, Shadow& s, const PromptIo& io, const fle_basalt_prompt_args& a, SaveCheck& c) {
    const size_t g_bytes = (size_t) GDN_FLOATS * std::max(s.n_gdn, 1) * 4, pool_bytes = (size_t) (s.max_cells / 4 + 2) * ID * 4;
    std::vector<std::pair<void*, std::pair<void*, size_t>>> snaps;   // copy, original, bytes
    auto snap = [&](void* src, size_t bytes) {
        void* p = nullptr;
        CK(cudaMalloc(&p, bytes));
        CK(cudaMemcpy(p, src, bytes, cudaMemcpyDeviceToDevice));
        snaps.push_back({p, {src, bytes}});
    };
    snap(s.gdn, g_bytes);
    snap(s.ple_hist, PLE_HIST_FLOATS * 4);
    for (int il = 0; il < NL; ++il) {
        if (!s.W->layers[(size_t) il].qsa) continue;
        snap(s.q[il].idx_tail, 3 * ID * 4);
        snap(s.q[il].idx_dead, ID * 4);
        snap(s.q[il].idx_pooled, pool_bytes);
        snap(s.q[il].idx_block_pos, 16);
    }
    CK(cudaDeviceSynchronize());   // (device to device copies on the default stream: the host does not wait for them, and the chain's stream is not ordered behind them)
    const size_t vb = a.embd_type == 1 ? 2 : 4;
    c.s.resize((size_t) a.n_save); c.r.resize((size_t) a.n_save); c.p.resize((size_t) a.n_save);
    // the floor of the save check: pass 0 cuts once more in the middle of every piece, pass 1 is the reference.  Their difference is what a cut alone changes (grids, rounding, routes)
    SaveCheck f;
    f.s.resize((size_t) a.n_save); f.r.resize((size_t) a.n_save); f.p.resize((size_t) a.n_save);
    for (int pass = 0; pass < 2; ++pass) {
    int64_t done = 0;
    for (int k = 0; k <= a.n_save; ++k) {
        const int64_t ende = k < a.n_save ? a.save_rows[k] : a.n_rows;
        for (int half = pass == 0 ? 0 : 1; half < 2; ++half) {
        const int64_t to = half == 0 ? done + (ende - done) / 2 : ende;
        if (to > done) {
            PromptOut out;
            out.rows_pinned = a.host_pinned == 1;
            out.rows_bf16 = a.embd_type == 1;
            prompt_run(*s.prompt, io, a.pos + done, to - done, (int) std::max<int64_t>(0, std::min<int64_t>((int64_t) a.n_out0 - done, to - done)), (const char*) a.embd + (size_t) done * N * vb,
                       (const char*) a.ple_embd + (size_t) done * N * vb, out);
            CK(cudaStreamSynchronize(s.cs));
            done = to;
        }
        }
        SaveCheck& z = pass == 0 ? f : c;
        if (k < a.n_save) arena_state_host(s, a.save_cells[k].replay != 0, z.s[(size_t) k], z.r[(size_t) k], z.p[(size_t) k]);
    }
    if (pass == 0) {
        for (auto& x : snaps) CK(cudaMemcpy(x.second.first, x.first, x.second.second, cudaMemcpyDeviceToDevice));
        CK(cudaDeviceSynchronize());
    }
    }
    for (int k = 0; k < a.n_save; ++k)
        std::fprintf(stderr, "  floor after row %d: GDN state rel. L2 %.2e, conv history %.2e, PLE history %.2e (the same rows with one cut more)\n", (int) a.save_rows[k],
                     rel_l2(c.s[(size_t) k].data(), f.s[(size_t) k].data(), c.s[(size_t) k].size()), rel_l2(c.r[(size_t) k].data(), f.r[(size_t) k].data(), c.r[(size_t) k].size()),
                     rel_l2(c.p[(size_t) k].data(), f.p[(size_t) k].data(), c.p[(size_t) k].size()));
    const size_t cap = (size_t) GDN_FLOATS * std::max(s.n_gdn, 1) + (size_t) s.n_qsa * (4 * ID + 4 + (size_t) ((a.pos + a.n_rows) / 4 + 2) * ID) + PLE_HIST_FLOATS + 1024;
    c.dig.resize(cap);
    const int64_t nd = fle_basalt_state_digest(ctx, c.dig.data(), (int64_t) cap, a.pos + a.n_rows);
    if (nd < 0) throw std::runtime_error("save check: digest: " + g_err);
    c.dig.resize((size_t) nd);
    for (auto& x : snaps) CK(cudaMemcpy(x.second.first, x.first, x.second.second, cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());
    for (auto& x : snaps) cudaFree(x.first);
}
void prompt_save_check_end(fle_basalt_ctx* ctx, Shadow& s, const fle_basalt_prompt_args& a, const SaveCheck& c) {
    auto line = [](const char* what, int64_t row, const float* x, const float* y, size_t n) {
        size_t ne = 0;
        for (size_t i = 0; i < n; ++i) ne += std::memcmp(x + i, y + i, 4) != 0;
        std::fprintf(stderr, "  state after row %lld, %s: %zu of %zu values with other bits, rel. L2 %.2e\n", (long long) row, what, ne, n, rel_l2(x, y, n));
    };
    std::fprintf(stderr, "fle-basalt prompt save check: %d rows at position %d, %d states inside; reference = the same rows cut there\n", a.n_rows, a.pos, a.n_save);
    for (int k = 0; k < a.n_save; ++k) {
        std::vector<float> hs, hr;
        for (int il = 0; il < NL; ++il) {
            if (s.W->layers[(size_t) il].qsa) continue;
            const float *ps = (const float*) a.save_cells[k].s[il], *pr = (const float*) a.save_cells[k].r[il];
            hs.insert(hs.end(), ps, ps + kRowS);
            hr.insert(hr.end(), pr, pr + kRowR);
        }
        line("GDN state   ", a.save_rows[k], c.s[(size_t) k].data(), hs.data(), hs.size());
        line("conv history", a.save_rows[k], c.r[(size_t) k].data(), hr.data(), hr.size());
        line("PLE history ", a.save_rows[k], c.p[(size_t) k].data(), (const float*) a.save_cells[k].ple_hist, kRowPle);
    }
    std::vector<float> d(c.dig.size());
    const int64_t nd = fle_basalt_state_digest(ctx, d.data(), (int64_t) d.size(), a.pos + a.n_rows);
    if (nd != (int64_t) c.dig.size()) throw std::runtime_error("save check: digest size");
    line("whole arena ", a.n_rows, c.dig.data(), d.data(), d.size());
}
}  // namespace

FLE_BASALT_EXPORT int fle_basalt_prompt_run(fle_basalt_ctx* ctx, fle_basalt_prompt_args* a) {
    if (ctx != nullptr && a != nullptr && a->n_rows == 0) {   // question only: does the chain take this model?  Asked before the arena exists, so the weights alone answer
        std::string why = "no weights";
        bool native = false;
        if (ctx->w != nullptr && prompt_takes(*ctx->w, why, native)) return FLE_BASALT_OK;
        return fail_code(FLE_BASALT_E_NOT_IMPL, "prompt: " + why);
    }
    if (ctx == nullptr || ctx->sh == nullptr || a == nullptr || a->embd == nullptr || a->ple_embd == nullptr || a->n_rows < 1 || a->n_out0 < 0 || a->n_out0 >= a->n_rows)
        return FLE_BASALT_E_ARG;
    try {
        Shadow& s = *ctx->sh;
        CK(cudaSetDevice(s.gpu));
        const double t0 = now_ms();
        fenster_weg(ctx);
        commit_join(s);
        CK(cudaDeviceSynchronize());   // FLE's queue and the previous commit are done (the head's hc read needs every CTA resident)
        const int64_t pos = a->pos, T = a->n_rows;
        if (pos != s.valid_pos) return fail("prompt: the arena holds the state for position " + std::to_string(s.valid_pos) + ", not " + std::to_string(pos));
        if (s.win_rows != 0) return fail("prompt: an uncommitted window is open");
        if (a->n_vocab != VOCAB) return fail("prompt: n_vocab " + std::to_string(a->n_vocab) + " != 248320");
        if (!s.fq8) {   // not an error: FLE reads the prompts itself (the caller aborts on anything but NOT_IMPL)
            static bool told = false;
            if (!told) std::fprintf(stderr, "fle-basalt prompt: the prompt chain needs -ctk q8_0 -ctv q8_0: FLE's own graph reads the prompts, slower\n");
            told = true;
            return fail_code(FLE_BASALT_E_NOT_IMPL, "prompt: the prompt chain needs FLE's q8_0 cells (-ctk q8_0 -ctv q8_0)");
        }
        if (pos + T > s.max_cells) return fail("prompt: position " + std::to_string(pos) + " + " + std::to_string(T) + " exceeds the arena");
        PromptIo io = prompt_io(s);
        io.rows_bf16 = a->embd_type == 1;
        if (s.prompt == nullptr) {
            if (s.prompt_tried) return fail_code(FLE_BASALT_E_NOT_IMPL, "prompt: " + s.prompt_why);
            s.prompt_tried = true;
            // the chunk: the caller's largest call (FLE_BASALT_PROMPT_CHUNK: that many rows), smaller while too little device memory is left; never below 1024, and 1024 + 64 is
            // not cut further (a second chunk per ubatch costs more than the memory it frees).  With experts in host memory every chunk streams all of them: a lower limit
            const bool lean = prompt_lean();
            const char* e = std::getenv("FLE_BASALT_PROMPT_CHUNK");
            const int want = e != nullptr ? std::atoi(e) : 0;
            const int need = a->n_rows_max > 0 ? (std::min(a->n_rows_max, (lean ? 16384 : 4096) + 64) + 63) & ~63 : 0;
            int tmax = want > 0 ? want : need > 0 ? need : 4096;
            if (lean && want > 0 && need > want && need - want <= 64) tmax = need;   // the ubatch and FLE's pending rows in one chunk
            bool streams = false;
            for (const Layer& L : s.W->layers) streams = streams || L.experts.stage;
            const size_t keep = (size_t) (lean && streams ? 400 : 800) << 20;
            for (int tm = tmax;;) {
                const int next = !lean ? tm / 2 : tm <= 1024 + 64 ? tm : std::max(1024, (tm / 2 + 63) & ~63);
                bool oom = false;
                try { s.prompt = prompt_make(*s.W, s.gpu, s.cs, io, tm, s.prompt_why); }
                catch (const std::exception& x) { oom = true; s.prompt = nullptr; s.prompt_why = x.what(); cudaGetLastError(); }
                if (lean ? next == tm : want > 0 || tm <= 1024) break;
                size_t vfree = 0, vtot = 0;
                CK(cudaMemGetInfo(&vfree, &vtot));
                if (!oom && (s.prompt == nullptr || vfree >= keep)) break;   // the wrong model, or enough room left
                if (s.prompt) { CK(cudaDeviceSynchronize()); prompt_free(s.prompt); s.prompt = nullptr; }
                std::fprintf(stderr, "fle-basalt prompt: %.0f MiB of device memory left with chunks of %d rows: trying %d\n", vfree / 1048576.0, tm, next);
                tm = next;
            }
            if (s.prompt == nullptr) {
                std::fprintf(stderr, "fle-basalt prompt: stage 1b chain not available (%s): FLE's own graph reads the prompts\n", s.prompt_why.c_str());
                return fail_code(FLE_BASALT_E_NOT_IMPL, "prompt: " + s.prompt_why);
            }
            if (a->n_rows_max > prompt_tmax(*s.prompt))
                std::fprintf(stderr, "fle-basalt prompt: warning: chunks of %d rows for ubatches of up to %d: a full ubatch runs as several chunks%s\n", prompt_tmax(*s.prompt), a->n_rows_max,
                             streams ? ", each streams the experts in host memory again" : "");
        }
        const int n_out0 = a->n_out0;
        const int64_t n_out = T - n_out0;
        static const int n_check = std::getenv("FLE_BASALT_PROMPT_CHECK") != nullptr ? std::atoi(std::getenv("FLE_BASALT_PROMPT_CHECK")) : 0;
        const bool check = (int64_t) s.n_prompt_check < n_check && T <= prompt_tmax(*s.prompt);
        if (check && a->embd_type == 1) return fail("prompt: FLE_BASALT_PROMPT_CHECK reads FP32 rows");
        PromptShot ref, got;
        if (check && a->ple_ready != nullptr && a->ple_ready(a->ple_user) != 0) return fail("prompt: the caller's PLE rows are not available");
        if (check) {
            // snapshot of the arena state at pos (GDN rows, indexer state, PLE history), the reference windows, its results, the snapshot back
            const size_t g_bytes = (size_t) GDN_FLOATS * std::max(s.n_gdn, 1) * 4, pool_bytes = (size_t) (s.max_cells / 4 + 2) * ID * 4;
            std::vector<void*> snaps;
            auto snap = [&](const void* src, size_t bytes) {
                void* p = nullptr;
                CK(cudaMalloc(&p, bytes));
                CK(cudaMemcpy(p, src, bytes, cudaMemcpyDeviceToDevice));
                snaps.push_back(p);
                return p;
            };
            void* sg = snap(s.gdn, g_bytes);
            void* sp = snap(s.ple_hist, PLE_HIST_FLOATS * 4);
            std::vector<void*> sq(NL * 4, nullptr);
            for (int il = 0; il < NL; ++il) {
                if (!s.W->layers[(size_t) il].qsa) continue;
                sq[il * 4 + 0] = snap(s.q[il].idx_tail, 3 * ID * 4);
                sq[il * 4 + 1] = snap(s.q[il].idx_dead, ID * 4);
                sq[il * 4 + 2] = snap(s.q[il].idx_pooled, pool_bytes);
                sq[il * 4 + 3] = snap(s.q[il].idx_block_pos, 16);
            }
            float* ref_h = nullptr;
            float* ref_lg = nullptr;
            CK(cudaMalloc((void**) &ref_h, (size_t) n_out * D * 4));
            CK(cudaMalloc((void**) &ref_lg, (size_t) VOCAB * 4));
            int64_t done = 0;
            for (bool first = true; done < T; first = false) {
                const int pre = first ? n_out0 : 0;
                const int take = (int) std::min<int64_t>(MT - pre, T - done - pre);
                const int nr = pre + take;
                fle_basalt_window_step_args w{};
                w.pos = (int32_t) s.valid_pos; w.n_rows = nr; w.n_out0 = pre; w.n_vocab = VOCAB;
                w.embd = a->embd + done * N; w.ple_embd = a->ple_embd + done * N;
                const bool last_w = done + nr == T;
                w.logits_dev = last_w ? ref_lg : nullptr;
                w.n_logits = last_w ? 1 : -1;
                for (int j = 0; j < take; ++j) w.h_rows[0][j] = ref_h + (size_t) (done + pre + j - n_out0) * D;
                int rc = fle_basalt_window_run(ctx, &w);
                if (rc != FLE_BASALT_OK) throw std::runtime_error("reference window failed: " + g_err);
                if (nr > 1 && (rc = fle_basalt_window_commit(ctx, nr)) != FLE_BASALT_OK) throw std::runtime_error("reference commit failed: " + g_err);
                done += nr;
            }
            commit_join(s);
            CK(cudaDeviceSynchronize());
            const size_t dig_cap = (size_t) GDN_FLOATS * std::max(s.n_gdn, 1) + (size_t) s.n_qsa * (4 * ID + 4 + (size_t) ((pos + T) / 4 + 2) * ID) + PLE_HIST_FLOATS + 1024;
            ref.dig.resize(dig_cap);
            int64_t nd = fle_basalt_state_digest(ctx, ref.dig.data(), (int64_t) ref.dig.size(), (int32_t) (pos + T));
            if (nd < 0) throw std::runtime_error("reference digest: " + g_err);
            ref.dig.resize((size_t) nd);
            shot_cells(s, pos + n_out0, n_out, ref);
            ref.h.resize((size_t) n_out * D);
            CK(cudaMemcpy(ref.h.data(), ref_h, ref.h.size() * 4, cudaMemcpyDeviceToHost));
            ref.logits.resize(VOCAB);
            CK(cudaMemcpy(ref.logits.data(), ref_lg, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
            cudaFree(ref_h);
            cudaFree(ref_lg);
            // the arena back to pos (FLE's cells of the rows are written again by the chain)
            CK(cudaMemcpy(s.gdn, sg, g_bytes, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(s.ple_hist, sp, PLE_HIST_FLOATS * 4, cudaMemcpyDeviceToDevice));
            for (int il = 0; il < NL; ++il) {
                if (!s.W->layers[(size_t) il].qsa) continue;
                CK(cudaMemcpy(s.q[il].idx_tail, sq[il * 4 + 0], 3 * ID * 4, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(s.q[il].idx_dead, sq[il * 4 + 1], ID * 4, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(s.q[il].idx_pooled, sq[il * 4 + 2], pool_bytes, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(s.q[il].idx_block_pos, sq[il * 4 + 3], 16, cudaMemcpyDeviceToDevice));
            }
            for (void* p : snaps) cudaFree(p);
            s.valid_pos = (int) pos;
            s.win_rows = 0;
            io = prompt_io(s);
            io.rows_bf16 = a->embd_type == 1;
        }
        SaveCheck save_ref;
        static int n_save_check = std::getenv("FLE_BASALT_PROMPT_SAVE_CHECK") != nullptr ? std::atoi(std::getenv("FLE_BASALT_PROMPT_SAVE_CHECK")) : 0;
        const bool save_check = a->n_save > 0 && n_save_check > 0 && !check;
        if (a->n_save > 0) {
            if (a->save_rows == nullptr || a->save_cells == nullptr) return fail("prompt: n_save without save_rows / save_cells");
            for (int k = 0; k < a->n_save; ++k) {
                if (a->save_rows[k] < 1 || a->save_rows[k] > T || (k > 0 && a->save_rows[k] <= a->save_rows[k - 1])) return fail("prompt: save_rows are not ascending rows of the call");
                for (int il = 0; il < NL; ++il)
                    if (!s.W->layers[(size_t) il].qsa && (a->save_cells[k].s[il] == nullptr || a->save_cells[k].r[il] == nullptr)) return fail("prompt: save_cells: a GDN row is missing");
                if (a->save_cells[k].ple_hist == nullptr) return fail("prompt: save_cells: the PLE history is missing");
            }
        }
        if (save_check) {
            if (a->ple_ready != nullptr && a->ple_ready(a->ple_user) != 0) return fail("prompt: the caller's PLE rows are not available");
            --n_save_check;
            prompt_save_check_begin(ctx, s, io, *a, save_ref);
        }
        PromptOut out;
        out.n_save = a->n_save; out.save_rows = a->save_rows; out.save_cells = a->save_cells; out.save_ready = a->save_ready; out.save_user = a->save_user;
        out.rows_bf16 = a->embd_type == 1;
        out.emb_id = a->host_pinned == 1 ? a->embd_id : 0;
        if (a->host_pinned == 1) { out.next_embd = a->next_embd; out.next_user = a->next_user; }
        for (int d = 0; d < 2; ++d) { out.h_dev[d] = a->h_dev[d]; out.h_ld[d] = a->h_ld[d]; out.h_idx[d] = a->h_idx[d]; }
        if (a->logits_all == 1) {
            if (a->logits_dev == nullptr) return fail("prompt: logits_all without logits_dev");
            out.logits_all = a->logits_dev;
        }
        if (!check && !save_check) { out.ple_ready = a->ple_ready; out.ple_user = a->ple_user; }   // (the check waited for the rows before its reference)
        out.rows_pinned = a->host_pinned == 1;   // (they stay valid until this call returns: the stream is synchronized below)
        const double t_run = now_ms();
        if (const fle_basalt_moecache_ctl* mc = ctx->w->stage.ctl; mc != nullptr && mc->gen != mc->gen_seen) prompt_banks_return(*s.prompt);   // (new slot maps: the ring borrows by them)
        stage_mirror(*ctx->w, nullptr);   // Marble MoE: FLE's slot maps, if its own graph changed them (the chain reads cached experts from the banks)
        const float* last = prompt_run(*s.prompt, io, pos, T, n_out0, a->embd, a->ple_embd, out);
        if ((a->logits_dev != nullptr && a->logits_all != 1) || check) prompt_head(s, last, a->logits_all == 1 ? nullptr : a->logits_dev);
        CK(cudaStreamSynchronize(s.cs));
        prompt_side_wait(*s.prompt);
        CK(cudaGetLastError());
        if (save_check) prompt_save_check_end(ctx, s, *a, save_ref);
        if (const unsigned long long wa = K::wait_abort_code()) {
            const std::string why = K::wait_abort_text(wa);
            K::wait_abort_clear();
            throw std::runtime_error("wait_abort in the head's hc read: " + why);
        }
        s.valid_pos = (int) (pos + T);
        a->plan_err = 0;
        if (check) {
            got.dig.resize(ref.dig.capacity());
            const int64_t nd = fle_basalt_state_digest(ctx, got.dig.data(), (int64_t) got.dig.size(), (int32_t) (pos + T));
            if (nd < 0) throw std::runtime_error("digest: " + g_err);
            got.dig.resize((size_t) nd);
            shot_cells(s, pos + n_out0, n_out, got);
            got.h.resize((size_t) n_out * D);
            CK(cudaMemcpy(got.h.data(), prompt_rows(*s.prompt) + (size_t) n_out0 * D, got.h.size() * 4, cudaMemcpyDeviceToHost));
            got.logits.resize(VOCAB);
            CK(cudaMemcpy(got.logits.data(), s.head_logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
            ++s.n_prompt_check;
            prompt_compare(s, ref, got, pos, T, n_out0);
        }
        ++s.n_prompt;
        s.n_prompt_rows += (uint64_t) T;
        a->ms_step = now_ms() - t0;
        s.ms_prompt += now_ms() - t_run;
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        cudaDeviceSynchronize();   // no copy may read the caller's rows after the return
        if (ctx->sh) { ctx->sh->valid_pos = -1; ctx->sh->win_rows = 0; }
        return fail(std::string("prompt: ") + e.what());
    }
}

// ---------------------------------------------------------------------------------------------------------------- V2 (Marble): the MTP draft layer, shadow step
namespace { bool mtp_hnorm_ganz(); }   // below: FLE_MTP_HNORM_VOLL
// fle_basalt_mtp_shadow_step: the draft layer (fle_basalt_mtp_init) for n_rows rows with Basalt's kernels, next to FLE's ggml draft graph (V2b check).  Per row:
// e = rms(embd) * enorm; h_s = rms(h[s]) * hnorm[s] (FLE's per-stream convention); R[s] = eh_e e + eh_h h_s; then the layer as the 40 (hc_fused_read, qsa_mid,
// ffn_part), the head mixer of the draft (nextn.hc_head) and the full output head.  Out: logits [n_rows][248320] and h_nextn = R after the layer [n_rows][8192].
// The draft context's K/V and indexer rows of the layer come in cells.k[0] / v[0] / idx[0] (q8_0 only: S5 rows, FLE's rotation in cells.rot); FLE's graph has already
// written this step's rows there, Basalt reads them and writes nothing (shadow).  The layer's indexer state is rebuilt from the raw keys of cells 0..pos[0]-1 each call.
// Needs the main arena (a hand-over happened: FLE_BASALT=1) for its scratch buffers; the main state (GDN, PLE, the 40 indexers) is not touched.
FLE_BASALT_EXPORT int fle_basalt_mtp_shadow_step(fle_basalt_ctx* ctx, fle_basalt_mtp_shadow_args* a) {
    if (ctx == nullptr || a == nullptr || a->n_rows < 1 || a->n_rows > MT || a->pos == nullptr || a->embd == nullptr || a->h_rows == nullptr || a->logits == nullptr ||
        a->h_out == nullptr)
        return FLE_BASALT_E_ARG;
    if (ctx->wm == nullptr || ctx->wm->mtp.il < 0) return fail("mtp: the draft layer is not built (fle_basalt_mtp_init)");
    if (ctx->sh == nullptr) return fail("mtp: the shadow step needs the main arena (FLE_BASALT=1 and a first hand-over)");
    try {
        Shadow& s = *ctx->sh;
        const Weights& Wm = *ctx->wm;
        if (ctx->wm != nullptr && ctx->wm->nextn.out_host) return fail("mtp shadow step: output.weight is in host memory");
        CK(cudaSetDevice(s.gpu));
        const int T = a->n_rows;
        const fle_basalt_cells& dc = a->cells;
        const int64_t kv_q8 = (int64_t) NKV * HD / 32 * 34, ix_q8 = (int64_t) 2 * ID / 32 * 34;
        if (dc.kv_row_bytes != kv_q8 || dc.idx_row_bytes != ix_q8 || dc.k[0] == nullptr || dc.v[0] == nullptr || dc.idx[0] == nullptr)
            return fail("mtp: the draft context's cells must be q8_0 (-ctkd q8_0 -ctvd q8_0): rows " + std::to_string(dc.kv_row_bytes) + " / " + std::to_string(dc.idx_row_bytes));
        const int pos0 = a->pos[0];
        if (pos0 < 0 || pos0 + T > s.max_cells) return fail("mtp: position outside the arena");
        // an open main window is fine: its commit reads the GDN window buffers, the 40 layers' tail snapshots, ple_snap / ple_hist0 and d_nkeep / d_cpos, none of which
        // this step touches (it uses the scratch rows, s.step / s.pos / d_pos0, which the next window sets again)
        if (!s.mq_ready) {
            s.mq.idx_tail = dalloc_zero<float>(3 * ID); s.mq.idx_dead = dalloc_zero<float>(ID);
            s.mq.idx_pooled = dalloc_zero<float>((size_t) (s.max_cells / 4 + 2) * ID); s.mq.idx_block_pos = dalloc_zero<int32_t>(4);
            s.mq.w_raw = dalloc_zero<float>((size_t) ID * MT); s.mq.w_snap = dalloc_zero<float>(3 * ID);
            s.mtp_en = dalloc_zero<float>((size_t) N * MT); s.mtp_hn = dalloc_zero<float>((size_t) D * MT);
            s.mtp_ye = dalloc_zero<float>((size_t) N * MT); s.mtp_yh = dalloc_zero<float>((size_t) D * MT);
            s.mtp_xq = dalloc_zero<uint8_t>((size_t) (N / 32) * 36 * HC * MT + 4096);
            s.mq_ready = true;
        }
        cudaStream_t cs = s.cs;
        CK(cudaDeviceSynchronize());
        // the layer's indexer from the raw keys of cells 0..pos0-1 (as the main hand-over does)
        CK(cudaMemsetAsync(s.mq.idx_tail, 0, 3 * ID * 4, cs));
        CK(cudaMemsetAsync(s.mq.idx_dead, 0, ID * 4, cs));
        CK(cudaMemsetAsync(s.mq.idx_pooled, 0, (size_t) (s.max_cells / 4 + 2) * ID * 4, cs));
        CK(cudaMemsetAsync(s.mq.idx_block_pos, 0, 16, cs));
        if (pos0 > 0) {
            fle_basalt_q8::idx_raw_q8(dc.idx[0], dc.idx_row_bytes, s.raw32, pos0, cs);
            const K::QsaIndexerBuffers ib{s.mq.idx_tail, s.mq.idx_dead, s.mq.idx_pooled, ID, s.mq.idx_block_pos};
            K::native_qsa_indexer_append_batch(s.raw32, pos0, 0, 0, Wm.mtp.ik_norm, EPS, ib, s.S, s.max_cells, K::rope_scaling(), cs);
        }
        // rows: positions, embeddings
        std::fill(s.hs.begin(), s.hs.end(), 0);
        std::fill(s.hp.begin(), s.hp.end(), 0);
        for (int t = 0; t < T; ++t) {
            K::qsa_step_fill(s.hs.data() + (size_t) t * K::kStepCount, a->pos[t], s.S);
            for (int h = 0; h < NH; ++h) s.hp[(size_t) t * NH + h] = a->pos[t];
            for (int h = 0; h < NKV; ++h) s.hp[(size_t) MT * NH + (size_t) t * NKV + h] = a->pos[t];
            for (int h = 0; h < IQ; ++h) s.hp[(size_t) MT * (NH + NKV) + (size_t) t * IQ + h] = a->pos[t];
        }
        CK(cudaMemcpyAsync(s.step, s.hs.data(), s.hs.size() * 4, cudaMemcpyHostToDevice, cs));
        CK(cudaMemcpyAsync(s.pos, s.hp.data(), s.hp.size() * 4, cudaMemcpyHostToDevice, cs));
        CK(cudaMemcpyAsync(s.emb, a->embd, (size_t) T * N * 4, cudaMemcpyHostToDevice, cs));
        s.h_pos0[0] = pos0;
        s.h_pos0[1] = T;   // kv_post skips every row: FLE's graph wrote this step's K/V already (shadow)
        CK(cudaMemcpyAsync(s.d_pos0, s.h_pos0.data(), 8, cudaMemcpyHostToDevice, cs));
        // e and h: RMS norms, eh_proj halves, R = yh + ye on every stream
        K::native_qsa_rms_norm_weighted(s.emb, Wm.nextn.enorm, s.mtp_en, N, T, EPS, cs);
        for (int t = 0; t < T; ++t)
            for (int st = 0; st < HC; ++st) {
                if (mtp_hnorm_ganz()) {   // one row of the whole width
                    K::native_qsa_rms_norm_weighted(a->h_rows[t], Wm.nextn.hnorm, s.mtp_hn + (size_t) t * D, D, 1, EPS, cs);
                    break;
                }
                K::native_qsa_rms_norm_weighted(a->h_rows[t] + (size_t) st * N, Wm.nextn.hnorm + (size_t) st * N, s.mtp_hn + ((size_t) t * HC + st) * N, N, 1, EPS, cs);
            }
        K::native_quantize_q8_1(s.mtp_en, s.mtp_xq, N, T, cs);
        K::native_mmvq(Wm.nextn.eh_type, Wm.nextn.eh_e, s.mtp_xq, s.mtp_ye, N, N, T, cs);
        for (int r0 = 0; r0 < T * HC; r0 += 8) {   // mmvq takes at most 8 rows
            const int nr = std::min(8, T * HC - r0);
            K::native_quantize_q8_1(s.mtp_hn + (size_t) r0 * N, s.mtp_xq, N, nr, cs);
            K::native_mmvq(Wm.nextn.eh_type, Wm.nextn.eh_h, s.mtp_xq, s.mtp_yh + (size_t) r0 * N, N, N, nr, cs);
        }
        K::add_streams_broadcast(s.mtp_yh, s.mtp_ye, s.R, N, HC, T, cs);
        // the layer
        s.T = T;
        s.dbl = false;
        const Layer& L = Wm.mtp;
        {
            K::HcFusedArgs h;
            h.n_embd = N; h.T = T; h.R = s.R; h.R_out = s.R; h.apply = false;
            h.bo_prev = s.moe_out; h.inj_prev = s.inj2;
            h.w_norm = L.attn.norm;
            h.w_down = (const uint16_t*) L.attn.down.key; h.w_up = (const uint16_t*) L.attn.up.key; h.w_inject = (const uint16_t*) L.attn.inject.key;
            h.eps = EPS; h.lo = s.lo; h.rs = s.rs; h.inject_out = s.inj; h.mixed = s.mixed; h.xn = s.xn; h.xq = s.xq;
            h.next_early = false;
            K::hc_fused_read(h, cs);
        }
        QsaCells cl;
        cl.k = dc.k[0]; cl.v = dc.v[0]; cl.idx = dc.idx[0]; cl.kv_row_bytes = dc.kv_row_bytes; cl.idx_row_bytes = dc.idx_row_bytes; cl.fq8 = true; cl.rot = dc.rot;
        qsa_mid_x(s, L, s.mq, cl, false);
        ffn_part(s, L, true);
        {
            K::HcFusedArgs h;
            h.n_embd = N; h.T = T; h.R = s.R; h.R_out = s.R; h.apply = true; h.bo_prev = s.moe_out; h.inj_prev = s.inj2;
            h.w_norm = Wm.nextn.head.norm;
            h.w_down = (const uint16_t*) Wm.nextn.head.down.key; h.w_up = (const uint16_t*) Wm.nextn.head.up.key;
            h.eps = EPS; h.lo = s.lo; h.rs = s.rs; h.mixed = s.head_mixed; h.xn = s.xn;
            K::hc_fused_read(h, cs);
        }
        K::native_quantize_q8_1(s.head_mixed, s.xq, N, T, cs);
        K::native_mmvq(Wm.nextn.out_type, Wm.nextn.out_w, s.xq, s.head_logits, N, VOCAB, T, cs);
        CK(cudaMemcpyAsync(a->logits, s.head_logits, (size_t) T * VOCAB * 4, cudaMemcpyDeviceToHost, cs));
        CK(cudaMemcpyAsync(a->h_out, s.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, cs));
        CK(cudaStreamSynchronize(cs));
        CK(cudaGetLastError());
        s.T = 1;
        if (const unsigned long long wa = K::wait_abort_code()) {
            K::wait_abort_clear();
            return fail("mtp: wait_abort (" + K::wait_abort_text(wa) + ")");
        }
        ++s.n_mtp;
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        if (ctx->sh) { ctx->sh->T = 1; ctx->sh->dbl = false; }
        return fail(std::string("mtp: ") + e.what());
    }
}

// ---------------------------------------------------------------------------------------------------------------- V2c (Marble): the draft rows replace FLE's ggml draft graph
// The draft context's ubatches (FLE_BASALT_MTP=1) come here instead of graph_compute: the catch-up after a target window (rows of the verified tokens with the target's h rows:
// K/V and indexer rows only, nobody reads their outputs) and the draft steps (one row: the full layer, the shortlist head, h_nextn).  Basalt writes the draft cells in place
// (q8_0, FLE's rotation), so FLE's ggml graph can take over any ubatch.  The layer's indexer state (pooled keys, tail) lives in s.mq and follows the positions like the main
// window: a catch-up is a window (snapshot + raw keys, committed with n_keep at the next step), a chain of steps is undone at the next catch-up; anything else rebuilds it.
namespace {
__global__ void mtp_fill_kernel(float* __restrict__ x, long long n, float v) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}
__global__ void mtp_scatter_kernel(const float* __restrict__ sub, const int32_t* __restrict__ ids, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[ids[i]] = sub[i];
}
// V2c-B: argmax over the shortlist logits with FLE's rule (fle_mtp_argmax over the scattered row: strict >, so the smallest token id wins a tie; the ids are ascending,
// so the smallest shortlist row).  One block of 1024.  tok[k] = token id, tok[8 + k] = shortlist row.  NaN never wins; all -inf/NaN: row 0 (FLE: token 0).
__global__ void mtp_argmax_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, int n, int32_t* __restrict__ tok, int k) {
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = x[j];
        if (v > bv) { bv = v; bi = j; }   // j grows: an equal value later never replaces
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        const int nw = blockDim.x >> 5;
        bv = l < nw ? sv[l] : -INFINITY;
        bi = l < nw ? si[l] : 0x7fffffff;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (l == 0) {
            if (bi == 0x7fffffff) bi = 0;
            tok[k] = ids[bi];
            tok[8 + k] = bi;
        }
    }
}
// FLE_WURF: draw of the draft head with the target's noise, plus the numbers its stop rule needs.  One block of 1024.
// tok as in mtp_argmax_kernel; feat[k * FLE_WURF_FEAT ..] = log q(draft), max log q, entropy, margin of the draw, log(1 - q(draft)) (q = softmax over the shortlist, T = 1)
__global__ void mtp_wurf_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, int n, int32_t* __restrict__ tok, int k, float inv_td, uint64_t key,
                                float* __restrict__ feat, bool noise) {
    __shared__ float a[1024], b[1024], c[1024];
    __shared__ int ia[1024];
    const int me = threadIdx.x, nt = blockDim.x;
    float s1 = -INFINITY, s2 = -INFINITY, m = -INFINITY;
    int i1 = 0x7fffffff;
    for (int j = me; j < n; j += nt) {
        const float v = x[j];
        if (!(v > -INFINITY)) continue;
        const float s = noise ? v * inv_td + fle_wurf_gumbel(key, (uint32_t) ids[j]) : v;
        if (s > s1) { s2 = s1; s1 = s; i1 = j; } else if (s > s2) { s2 = s; }
        if (v > m) m = v;
    }
    a[me] = s1; b[me] = s2; c[me] = m; ia[me] = i1;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (me < o) {
            const float t1 = a[me + o], t2 = b[me + o];
            if (t1 > a[me] || (t1 == a[me] && ia[me + o] < ia[me])) { b[me] = fmaxf(a[me], t2); a[me] = t1; ia[me] = ia[me + o]; }
            else b[me] = fmaxf(b[me], t1);
            c[me] = fmaxf(c[me], c[me + o]);
        }
        __syncthreads();
    }
    const float mx = c[0], w1 = a[0], w2 = b[0];
    int bi = ia[0];
    if (bi == 0x7fffffff) bi = 0;
    __syncthreads();
    float z = 0.0f, h = 0.0f;
    for (int j = me; j < n; j += nt) {
        const float d = x[j] - mx;
        if (!(d > -80.0f)) continue;
        const float e = expf(d);
        z += e; h += e * d;
    }
    a[me] = z; b[me] = h;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (me < o) { a[me] += a[me + o]; b[me] += b[me + o]; }
        __syncthreads();
    }
    if (me == 0) {
        const float lz = logf(a[0]), lq = x[bi] - mx - lz;
        tok[k] = ids[bi];
        tok[8 + k] = bi;
        float* f = feat + k * FLE_WURF_FEAT;
        f[0] = lq; f[1] = -lz; f[2] = lz - b[0] / a[0]; f[3] = fminf(w1 - w2, 10.0f); f[4] = log1pf(-fminf(expf(lq), 0.9999f));
    }
}
// ---- the draft layer's levers of 25 December 2026 (each read once, 0 = as before)
// FLE_BASALT_MTP_WURF_B=<blocks> (default 64, 0 = mtp_wurf_kernel's single block): the draw on that many blocks of 256 threads.
int mtp_wurf_b() {
    static const int n = [] { const int v = K::fle_schalter("FLE_BASALT_MTP_WURF_B", 64); return v <= 0 ? 0 : std::min(std::max(v, 2), 256); }();
    return n;
}
// FLE_BASALT_MTP_EIN (bits, default 3): 1 = the five input norms of a draft row in one launch, and the next row's embedding, step and position words in one launch instead of a kernel and
// three copies; 2 = the embedding's projection runs beside the four streams' one on a stream of its own.
int mtp_ein_bits() {
    static const int n = K::fle_schalter("FLE_BASALT_MTP_EIN", 3);
    return n;
}
bool mtp_ein() { return (mtp_ein_bits() & 1) != 0; }
// FLE_BASALT_MTP_WORT (default 2; needs FLE_BASALT_MTP_WURF_B): 1 = the draw kernel writes its results into page-locked host memory and then a word the host spins on (no copy, no event);
// 2 = the end of the chain takes that word as well instead of waiting for the stream.
int mtp_wort() {
    static const int n = mtp_wurf_b() == 0 ? 0 : K::fle_schalter("FLE_BASALT_MTP_WORT", 2);
    return n;
}
// FLE_BASALT_MTP_PDL (default 1; needs FLE_BASALT_PDL=1): the draft row is launched like a window's attention layer, its kernels as programmatic dependents.
bool mtp_pdl() {
    static const bool on = K::fle_schalter("FLE_BASALT_MTP_PDL", 1) != 0;
    return on;
}
// FLE_BASALT_MTP_NACH (default 1): the host does not wait for the catch-up of a window.  Whatever follows on the library's stream comes after it, and a window starts with a device wait.
// Only while the drafts run here (the last thing before the catch-up was a chain of this library): FLE's own draft graph reads the same cells on another stream.
bool mtp_nach() {
    static const bool on = [] {
        const char* m = std::getenv("FLE_BASALT_MTP");
        return K::fle_schalter("FLE_BASALT_MTP_NACH", 1) != 0 && !(m != nullptr && std::strcmp(m, "pruef") == 0);   // (the check mode runs FLE's graph behind every call)
    }();
    return on;
}
// FLE_BASALT_MTP_ZEILE (default 0): 1 = the first step's logits row always goes to FLE.  FLE takes the whole chain with FLE_BASALT_KETTE_TOK0=1 and never reads the row then.
bool mtp_zeile(int n_chain) {
    static const bool weg = [] {
        const char* e = std::getenv("FLE_BASALT_KETTE_TOK0");
        return e != nullptr && *e == '1' && K::fle_schalter("FLE_BASALT_MTP_ZEILE", 0) == 0;
    }();
    return !(weg && n_chain > 1);
}
// FLE_MTP_HNORM_VOLL=1 (a head trained with one norm over the whole width): those norms stay with the code that knows them.
bool mtp_hnorm_ganz() {
    static const bool on = K::fle_schalter("FLE_MTP_HNORM_VOLL", 0) != 0;
    return on;
}

// == ENTWURF-KERNE ANFANG (kernel tests cut this section out and build it alone)
// FLE_BASALT_MTP_WURF_B: mtp_wurf_kernel over many blocks of 256 threads, block b on rows [b per, (b + 1) per).  Each block leaves its two best scores, its largest logit m and, over
// exp(x - m), the sums of the softmax and of the entropy; the last block to arrive merges the shares in the blocks' order (a tree, so the same bits every time) and writes tok, feat.
// The drafted token, its shortlist row and the margin of the draw are mtp_wurf_kernel's bit for bit (same scores, same tie rule); the four numbers that come from sums differ in the
// last bits.  host != nullptr: the results also go there (tok [0..15], feat from [16] on), then `nr` into host[WURF_WORT], which the host polls.
constexpr int WURF_BL_MAX = 256;
constexpr int WURF_WORT = 16 + 8 * FLE_WURF_FEAT + 24;   // a cache line behind the results
struct WurfTeil { float s1, s2, m, z, h; int i1; int leer[2]; };
__device__ __forceinline__ void wurf_besser(WurfTeil& a, const WurfTeil& b) {   // the two best of both and the larger maximum; equal scores: the smaller row
    if (b.s1 > a.s1 || (b.s1 == a.s1 && b.i1 < a.i1)) { a.s2 = fmaxf(a.s1, b.s2); a.s1 = b.s1; a.i1 = b.i1; }
    else a.s2 = fmaxf(a.s2, b.s1);
    a.m = fmaxf(a.m, b.m);
}
__global__ void mtp_wurf_teil_kernel(const float* x, const int32_t* ids, int n, int32_t* tok, int k, float inv_td, uint64_t key, float* feat, bool noise, WurfTeil* teil, uint32_t* da,
                                     int32_t* host, uint32_t nr) {
    __shared__ WurfTeil a[256];
    __shared__ bool letzter;
    const int me = threadIdx.x, nt = blockDim.x, nb = gridDim.x;
    const int per = (n + nb - 1) / nb, j0 = blockIdx.x * per, j1 = min(n, j0 + per);
    K::pdl_wait();
    WurfTeil t{-INFINITY, -INFINITY, -INFINITY, 0.0f, 0.0f, 0x7fffffff, {0, 0}};
    for (int j = j0 + me; j < j1; j += nt) {
        const float v = x[j];
        if (!(v > -INFINITY)) continue;
        const float s = noise ? v * inv_td + fle_wurf_gumbel(key, (uint32_t) ids[j]) : v;
        if (s > t.s1) { t.s2 = t.s1; t.s1 = s; t.i1 = j; } else if (s > t.s2) { t.s2 = s; }
        if (v > t.m) t.m = v;
    }
    a[me] = t;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (me < o) wurf_besser(a[me], a[me + o]);
        __syncthreads();
    }
    const float mb = a[0].m;
    __syncthreads();
    float z = 0.0f, h = 0.0f;
    for (int j = j0 + me; j < j1; j += nt) {
        const float d = x[j] - mb;
        if (!(d > -80.0f)) continue;
        const float e = expf(d);
        z += e; h += e * d;
    }
    a[me].z = z; a[me].h = h;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (me < o) { a[me].z += a[me + o].z; a[me].h += a[me + o].h; }
        __syncthreads();
    }
    if (me == 0) {
        teil[blockIdx.x] = a[0];
        __threadfence();   // the share before the arrival
        letzter = atomicInc(da, (unsigned) nb - 1u) == (unsigned) nb - 1u;
    }
    __syncthreads();
    if (!letzter) return;
    __threadfence();
    WurfTeil r{-INFINITY, -INFINITY, -INFINITY, 0.0f, 0.0f, 0x7fffffff, {0, 0}};
    if (me < nb) {
        const volatile WurfTeil* p = teil + me;
        r.s1 = p->s1; r.s2 = p->s2; r.m = p->m; r.z = p->z; r.h = p->h; r.i1 = p->i1;
    }
    a[me] = r;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (me < o) wurf_besser(a[me], a[me + o]);
        __syncthreads();
    }
    const float mx = a[0].m, w1 = a[0].s1, w2 = a[0].s2;
    int bi = a[0].i1;
    if (bi == 0x7fffffff) bi = 0;
    __syncthreads();
    {   // the shares onto the common maximum: x - mx = (x - m) + dm
        const float dm = r.m - mx, f = dm > -80.0f ? expf(dm) : 0.0f;
        a[me].z = f > 0.0f ? r.z * f : 0.0f;
        a[me].h = f > 0.0f ? (r.h + dm * r.z) * f : 0.0f;
    }
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (me < o) { a[me].z += a[me + o].z; a[me].h += a[me + o].h; }
        __syncthreads();
    }
    if (me == 0) {
        const float lz = logf(a[0].z), lq = x[bi] - mx - lz;
        const int id = ids[bi];
        const float g[FLE_WURF_FEAT] = {lq, -lz, lz - a[0].h / a[0].z, fminf(w1 - w2, 10.0f), log1pf(-fminf(expf(lq), 0.9999f))};
        tok[k] = id;
        tok[8 + k] = bi;
        for (int i = 0; i < FLE_WURF_FEAT; ++i) feat[k * FLE_WURF_FEAT + i] = g[i];
        if (host != nullptr) {
            volatile int32_t* o = host;
            o[k] = id;
            o[8 + k] = bi;
            for (int i = 0; i < FLE_WURF_FEAT; ++i) o[16 + k * FLE_WURF_FEAT + i] = __float_as_int(g[i]);
            __threadfence_system();   // the results reach the host before the word
            o[WURF_WORT] = (int32_t) nr;
        }
    }
}

// FLE_BASALT_MTP_EIN: the words of a later row's step / pos / d_pos0 (mtp_fill_rows, uploaded with the chain), placed by the kernel that writes the row's embedding
struct MtpLage {
    const int32_t* src;
    int32_t *step, *pos, *pos0;
    int n_step, n_pos;
};
__device__ __forceinline__ void mtp_lage(const MtpLage& l, int i) {
    if (i < l.n_step) l.step[i] = l.src[i];
    else if (i < l.n_step + l.n_pos) l.pos[i - l.n_step] = l.src[i];
    else if (i < l.n_step + l.n_pos + 2) l.pos0[i - l.n_step - l.n_pos] = l.src[i];
}
// mtp_embd_q8_kernel / mtp_embd_bf16_kernel (t16 != nullptr) and the row's words; N threads or more, N >= n_step + n_pos + 2
__global__ void mtp_embd_lage_kernel(const uint8_t* __restrict__ t8, const uint16_t* __restrict__ t16, const int32_t* tok, int k, float* __restrict__ out, MtpLage l) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    mtp_lage(l, i);
    if (i >= N) return;
    if (t16 != nullptr) {
        out[i] = __uint_as_float((unsigned) t16[(size_t) tok[8 + k] * N + i] << 16);
        return;
    }
    const uint8_t* blk = t8 + (size_t) tok[8 + k] * (size_t) (N / 32 * 34) + (i >> 5) * 34;
    const float d = __half2float(*reinterpret_cast<const __half*>(blk));
    out[i] = d * (float) (int8_t) blk[2 + (i & 31)];
}
// == ENTWURF-KERNE ENDE

// The host's side of FLE_BASALT_MTP_WORT: spins until draw `nr` has written its word (its results lie in front of it).  A stream that ends or fails without it is an error.
void wurf_warten(const int32_t* host, uint32_t nr, cudaStream_t cs) {
    const volatile int32_t* w = host + WURF_WORT;
    for (uint64_t n = 1; (uint32_t) *w != nr; ++n) {
        if ((n & 0x3fff) != 0) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
            continue;
        }
        const cudaError_t q = cudaStreamQuery(cs);
        if (q == cudaErrorNotReady) continue;
        CK(q);
        if ((uint32_t) *w != nr) throw std::runtime_error("the draw kernel ended without its word");
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}

// V2c-B: the embedding row of the chosen token from the shortlist's Q8_0 rows (d * q in f32, as ggml's dequantize_row_q8_0 on the host)
__global__ void mtp_embd_q8_kernel(const uint8_t* __restrict__ table, const int32_t* __restrict__ tok, int k, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const uint8_t* row = table + (size_t) tok[8 + k] * (size_t) (N / 32 * 34);
    const uint8_t* blk = row + (i >> 5) * 34;
    const float d = __half2float(*reinterpret_cast<const __half*>(blk));
    out[i] = d * (float) (int8_t) blk[2 + (i & 31)];
}

__global__ void mtp_embd_bf16_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ tok, int k, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = __uint_as_float((unsigned) table[(size_t) tok[8 + k] * N + i] << 16);
}

void mtp_alloc(Shadow& s) {
    if (s.mq_ready) return;
    s.mq.idx_tail = dalloc_zero<float>(3 * ID); s.mq.idx_dead = dalloc_zero<float>(ID);
    s.mq.idx_pooled = dalloc_zero<float>((size_t) (s.max_cells / 4 + 2) * ID); s.mq.idx_block_pos = dalloc_zero<int32_t>(4);
    s.mq.w_raw = dalloc_zero<float>((size_t) ID * MT); s.mq.w_snap = dalloc_zero<float>(3 * ID);
    s.mtp_en = dalloc_zero<float>((size_t) N * MT); s.mtp_hn = dalloc_zero<float>((size_t) D * MT);
    s.mtp_ye = dalloc_zero<float>((size_t) N * MT); s.mtp_yh = dalloc_zero<float>((size_t) D * MT);
    s.mtp_xq = dalloc_zero<uint8_t>((size_t) (N / 32) * 36 * HC * MT + 4096);
    if (s.mtp_hin == nullptr) s.mtp_hin = dalloc_zero<float>((size_t) D * MT);
    if (s.mtp_lrow == nullptr) s.mtp_lrow = dalloc_zero<float>((size_t) VOCAB);
    if (mtp_wurf_b() > 0) {
        s.wurf_teil = dalloc_zero<WurfTeil>(WURF_BL_MAX);
        s.wurf_da = dalloc_zero<uint32_t>(4);
        CK(cudaDeviceSynchronize());   // the zeroing runs on the default stream, which the library's non-blocking streams do not wait for
    }
    CK(cudaEventCreateWithFlags(&s.ev_nach, cudaEventDisableTiming));
    s.mq_ready = true;
}

// == FRUEH-KERNE ANFANG (frueh-emu.py cuts this section out)
// ---- FLE_BASALT_FRUEH, part 2: the draft layer behind a window, without the host.
// The host's draw, foreseen from the window's candidate lists: per row the k best, their softmax, the nucleus (smallest head of the list with at least top_p), logit / temp + noise of
// the row's token index, the largest (common_sampler_sample with FLE_WURF: top-k, top-p, temperature, fle_wurf_ziehen).  A last-bit difference or another sampler only makes the guess wrong.
struct Vorwahl {
    int T, k, pos;
    bool wurf;                       // false: the largest logit
    float top_p, temp;
    int tok[MT];                     // the window's tokens
    unsigned long long key[MT];
};
// One block of 1024.  aus / host: see Shadow::Frueh::wahl and pin
__global__ void vorwahl_kernel(const int32_t* __restrict__ kand, Vorwahl w, const int32_t* __restrict__ ids, int n_fest, int n, int32_t* __restrict__ aus, volatile int32_t* host, uint32_t nr) {
    __shared__ float p[MT][32], g[MT][32];
    __shared__ int x[MT], zeile;
    __shared__ int angen, id;
    const int me = threadIdx.x, r = me >> 5, c = me & 31;
    if (r < w.T && c < w.k) {
        const int32_t* row = kand + r * KAND_STRIDE;
        const float* l = (const float*) (row + KAND_MAX);
        p[r][c] = row[c] >= 0 ? expf(l[c] - l[0]) : 0.0f;
        g[r][c] = row[c] >= 0 ? l[c] / w.temp + fle_wurf_gumbel(w.key[r], (uint32_t) row[c]) : -INFINITY;
    }
    __syncthreads();
    if (r < w.T && c == 0) {
        int m = w.k, best = 0;
        if (w.wurf) {
            if (w.top_p < 1.0f) {
                float sum = 0.0f, cum = 0.0f;
                for (int i = 0; i < w.k; ++i) sum += p[r][i];
                for (int i = 0; i < w.k; ++i) {
                    cum += p[r][i] / sum;
                    if (cum >= w.top_p) { m = i + 1; break; }
                }
            }
            for (int i = 1; i < m; ++i) if (g[r][i] > g[r][best]) best = i;
        }
        x[r] = kand[r * KAND_STRIDE + best];
    }
    if (me == 0) zeile = -1;
    __syncthreads();
    if (me == 0) {
        int a = 0;
        while (a < w.T - 1 && x[a] == w.tok[a + 1]) ++a;
        angen = a;
        id = x[a];
    }
    __syncthreads();
    // the token's row in the shortlist: the fixed part is ascending, the context's rows behind it are not
    for (int j = n_fest + me; j < n; j += blockDim.x) if (ids[j] == id) zeile = j;
    __syncthreads();
    if (me == 0) {
        int lo = 0, hi = n_fest;
        while (lo < hi) { const int m = (lo + hi) >> 1; if (ids[m] < id) lo = m + 1; else hi = m; }
        if (lo < n_fest && ids[lo] == id) zeile = lo;
        aus[0] = angen;
        aus[1] = id;
        aus[2] = zeile;
        for (int t = 0; t < MT; ++t) aus[8 + t] = t <= angen ? w.pos + t : -1;   // the rows the draft layer's indexer keeps
        host[0] = angen;
        host[1] = id;
        host[2] = zeile;
        __threadfence_system();   // the three words before the number
        host[16] = (int32_t) nr;
    }
}
// the foreseen draft row's inputs: the words of its position (table of one set per number of accepted drafts), its embedding row, the target's h row in front of it (straight into R)
struct Vorlage {
    MtpLage l;                       // src: the table
    int stride;
    const uint8_t* emb8;
    const float* h;                  // the window's h rows
    float *emb, *R;
};
__global__ void vorlage_kernel(const int32_t* __restrict__ wahl, Vorlage v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, a = wahl[0], z = wahl[2] >= 0 ? wahl[2] : 0;
    v.l.src += (size_t) a * v.stride;
    mtp_lage(v.l, i);
    if (i < N) {
        const uint8_t* blk = v.emb8 + (size_t) z * (size_t) (N / 32 * 34) + (i >> 5) * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        v.emb[i] = d * (float) (int8_t) blk[2 + (i & 31)];
    }
    if (i < D) v.R[i] = v.h[(size_t) a * D + i];
}
// == FRUEH-KERNE ENDE

// the indexer state from the raw keys of the cells 0..P-1 (as the main hand-over does)
void mtp_rebuild(Shadow& s, const Weights& Wm, const fle_basalt_cells& dc, int P, cudaStream_t cs) {
    CK(cudaMemsetAsync(s.mq.idx_tail, 0, 3 * ID * 4, cs));
    CK(cudaMemsetAsync(s.mq.idx_dead, 0, ID * 4, cs));
    CK(cudaMemsetAsync(s.mq.idx_pooled, 0, (size_t) (s.max_cells / 4 + 2) * ID * 4, cs));
    CK(cudaMemsetAsync(s.mq.idx_block_pos, 0, 16, cs));
    if (P > 0) {
        fle_basalt_q8::idx_raw_q8(dc.idx[0], dc.idx_row_bytes, s.raw32, P, cs);
        const K::QsaIndexerBuffers ib{s.mq.idx_tail, s.mq.idx_dead, s.mq.idx_pooled, ID, s.mq.idx_block_pos};
        K::native_qsa_indexer_append_batch(s.raw32, P, 0, 0, Wm.mtp.ik_norm, EPS, ib, s.S, s.max_cells, K::rope_scaling(), cs);
    }
    s.mq_valid = P; s.mq_win_rows = 0; s.mq_chain_n = 0;
    ++s.n_mtp_rebuild;
}

// the tail back to the snapshot in mq.w_snap (the state at pos0), then the first n_keep of the n_tok raw keys in mq.w_raw appended at pos0 + t (one launch, as the main commit)
// d_pos: the kept rows' positions are on the device already (FLE_BASALT_FRUEH: the card counted them)
void mtp_commit(Shadow& s, const Weights& Wm, int pos0, int n_tok, int n_keep, cudaStream_t cs, const int32_t* d_pos = nullptr) {
    if (s.hmcp.size() != (size_t) MT) s.hmcp.assign(MT, -1);
    if (s.d_mcpos == nullptr) s.d_mcpos = dalloc_zero<int32_t>(MT);
    for (int t = 0; t < MT; ++t) s.hmcp[(size_t) t] = t < n_keep ? pos0 + t : -1;
    if (d_pos == nullptr) CK(cudaMemcpyAsync(s.d_mcpos, s.hmcp.data(), (size_t) MT * 4, cudaMemcpyHostToDevice, cs));
    K::QsaCommitLayers a;
    K::QsaCommitLayer& q = a.layer[0];
    q.raw = s.mq.w_raw; q.tail_snap = s.mq.w_snap; q.gamma = Wm.mtp.ik_norm;
    q.tail = s.mq.idx_tail; q.dead = s.mq.idx_dead; q.pooled = s.mq.idx_pooled; q.block_pos = s.mq.idx_block_pos;
    q.max_cells = (int) s.max_cells; q.pooled_stride = ID;
    a.pos = d_pos != nullptr ? d_pos : s.d_mcpos; a.rope_pos = nullptr; a.rope_stride = 0; a.epsilon = EPS; a.n_layers = 1; a.n_tok = std::max(1, n_tok);
    K::native_qsa_indexer_commit_layers(a, s.S, K::rope_scaling(), cs);
    ++s.n_mtp_commit;
}

// brings the indexer state to "cells 0..P-1": commit of an open catch-up window, undo of a chain that started at P, or a rebuild
void mtp_bring_to(Shadow& s, const Weights& Wm, const fle_basalt_cells& dc, int P, bool rebuild, cudaStream_t cs) {
    if (!rebuild) {
        if (s.mq_win_rows > 0) {
            if (s.mq_valid == s.mq_win_pos0 && P >= s.mq_win_pos0 && P <= s.mq_win_pos0 + s.mq_win_rows) {
                mtp_commit(s, Wm, s.mq_win_pos0, s.mq_win_rows, P - s.mq_win_pos0, cs);
                s.mq_valid = P;
            } else {
                s.mq_valid = -1;
            }
        } else if (s.mq_chain_n > 0) {
            if (s.mq_valid == s.mq_chain_pos0 && P == s.mq_chain_pos0) {
                mtp_commit(s, Wm, P, 1, 0, cs);   // tail only
            } else {
                s.mq_valid = -1;
            }
        }
        s.mq_win_rows = 0;
        s.mq_chain_n = 0;
    }
    if (rebuild || s.mq_valid != P) mtp_rebuild(s, Wm, dc, P, cs);
}

// positions, embedding rows (host; NULL: already in s.emb), and R = eh_e (rms(e) * enorm) + eh_h (rms(h_s) * hnorm[s]) on every stream (as fle_basalt_mtp_shadow_step)
// the host rows of step / pos / d_pos0 for T rows at pos[] (s.hs, s.hp, s.h_pos0)
void mtp_fill_rows(Shadow& s, int T, const int32_t* pos) {
    std::fill(s.hs.begin(), s.hs.end(), 0);
    std::fill(s.hp.begin(), s.hp.end(), 0);
    for (int t = 0; t < T; ++t) {
        K::qsa_step_fill(s.hs.data() + (size_t) t * K::kStepCount, pos[t], s.S);
        for (int h = 0; h < NH; ++h) s.hp[(size_t) t * NH + h] = pos[t];
        for (int h = 0; h < NKV; ++h) s.hp[(size_t) MT * NH + (size_t) t * NKV + h] = pos[t];
        for (int h = 0; h < IQ; ++h) s.hp[(size_t) MT * (NH + NKV) + (size_t) t * IQ + h] = pos[t];
    }
    s.h_pos0[0] = pos[0];
    s.h_pos0[1] = 0;   // kv_post and the indexer rows write every row into the draft cells
}

// upload: false = step / pos / d_pos0 were set on the device already (the chain's device copies)
// gelesen: an event recorded once the caller's rows (embd, h_rows) are copied
void mtp_rows_in(Shadow& s, const Weights& Wm, int T, const int32_t* pos, const float* embd, const float* const* h_rows, cudaStream_t cs, bool upload = true, cudaEvent_t gelesen = nullptr) {
    if (upload) {
        mtp_fill_rows(s, T, pos);
        CK(cudaMemcpyAsync(s.step, s.hs.data(), s.hs.size() * 4, cudaMemcpyHostToDevice, cs));
        CK(cudaMemcpyAsync(s.pos, s.hp.data(), s.hp.size() * 4, cudaMemcpyHostToDevice, cs));
        CK(cudaMemcpyAsync(s.d_pos0, s.h_pos0.data(), 8, cudaMemcpyHostToDevice, cs));
    }
    if (embd != nullptr) CK(cudaMemcpyAsync(s.emb, embd, (size_t) T * N * 4, cudaMemcpyHostToDevice, cs));
    // the h rows into a device buffer first: FLE's graph input lives on the device (catch-up, rows from h_nextn_dev) or in pinned host memory (draft steps, rows from the host)
    // FLE_BASALT_MTP_EIN: the chain's own row (h = this row's R) is read in place, the projection writes R only after the norms; rows that follow each other go in one copy
    const bool ein = mtp_ein(), paar = ein && !mtp_hnorm_ganz();
    const float* hin = s.mtp_hin;
    if (paar && T == 1 && h_rows[0] == s.R) hin = s.R;
    else if (ein) {
        for (int t = 0, n = 1; t < T; t += n, n = 1) {
            while (t + n < T && h_rows[t + n] == h_rows[t] + (size_t) n * D) ++n;
            CK(cudaMemcpyAsync(s.mtp_hin + (size_t) t * D, h_rows[t], (size_t) n * D * 4, cudaMemcpyDefault, cs));
        }
    }
    else for (int t = 0; t < T; ++t) CK(cudaMemcpyAsync(s.mtp_hin + (size_t) t * D, h_rows[t], (size_t) D * 4, cudaMemcpyDefault, cs));
    if (gelesen != nullptr) CK(cudaEventRecord(gelesen, cs));
    const Weights& W = Wm;
    if (paar) K::native_qsa_rms_norm_zwei(s.emb, W.nextn.enorm, s.mtp_en, hin, W.nextn.hnorm, s.mtp_hn, N, T, HC, EPS, cs);
    else K::native_qsa_rms_norm_weighted(s.emb, W.nextn.enorm, s.mtp_en, N, T, EPS, cs);
    if (!paar) {
    if (mtp_hnorm_ganz()) K::native_qsa_rms_norm_weighted(s.mtp_hin, W.nextn.hnorm, s.mtp_hn, D, T, EPS, cs);   // the whole width: one launch for all rows
    else for (int t = 0; t < T; ++t)
        for (int st = 0; st < HC; ++st)
            K::native_qsa_rms_norm_weighted(s.mtp_hin + (size_t) t * D + (size_t) st * N, W.nextn.hnorm + (size_t) st * N, s.mtp_hn + ((size_t) t * HC + st) * N, N, 1, EPS, cs);
    }
    // FLE_BASALT_MTP_EIN bit 2: this product on qs[0], its q8_1 rows behind the eight the loop below uses (mtp_xq holds HC * MT rows); joined before the sum
    const bool neben = (mtp_ein_bits() & 2) != 0 && T <= MT;
    const cudaStream_t es = neben ? s.qs[0] : cs;
    uint8_t* const exq = (uint8_t*) s.mtp_xq + (neben ? (size_t) (N / 32) * 36 * 16 : 0);
    if (neben) {
        CK(cudaEventRecord(s.qev[0], cs));
        CK(cudaStreamWaitEvent(es, s.qev[0], 0));
    }
    K::native_quantize_q8_1(s.mtp_en, exq, N, T, es);
    K::native_mmvq(W.nextn.eh_type, W.nextn.eh_e, exq, s.mtp_ye, N, N, T, es);
    if (neben) CK(cudaEventRecord(s.qev[1], es));
    for (int r0 = 0; r0 < T * HC; r0 += 8) {   // mmvq takes at most 8 rows
        const int nr = std::min(8, T * HC - r0);
        K::native_quantize_q8_1(s.mtp_hn + (size_t) r0 * N, s.mtp_xq, N, nr, cs);
        K::native_mmvq(W.nextn.eh_type, W.nextn.eh_h, s.mtp_xq, s.mtp_yh + (size_t) r0 * N, N, N, nr, cs);
    }
    if (neben) CK(cudaStreamWaitEvent(cs, s.qev[1], 0));
    K::add_streams_broadcast(s.mtp_yh, s.mtp_ye, s.R, N, HC, T, cs);
}

void mtp_attn_mix(Shadow& s, const Layer& L, int T, cudaStream_t cs) {
    K::HcFusedArgs h;
    h.n_embd = N; h.T = T; h.R = s.R; h.R_out = s.R; h.apply = false;
    h.bo_prev = s.moe_out; h.inj_prev = s.inj2;
    h.w_norm = L.attn.norm;
    h.w_down = (const uint16_t*) L.attn.down.key; h.w_up = (const uint16_t*) L.attn.up.key; h.w_inject = (const uint16_t*) L.attn.inject.key;
    h.eps = EPS; h.lo = s.lo; h.rs = s.rs; h.inject_out = s.inj; h.mixed = s.mixed; h.xn = s.xn; h.xq = s.xq;
    h.next_early = s.pdl_run && (qsa_fenster() & 2) != 0;   // FLE_BASALT_MTP_PDL, as run_step's read in front of an attention layer
    K::PdlScope ps(s.pdl_run, true);
    K::hc_fused_read(h, cs);
}

QsaCells mtp_cells(const fle_basalt_cells& dc) {
    QsaCells cl;
    cl.k = dc.k[0]; cl.v = dc.v[0]; cl.idx = dc.idx[0]; cl.kv_row_bytes = dc.kv_row_bytes; cl.idx_row_bytes = dc.idx_row_bytes;
    cl.fq8 = true; cl.rot = dc.rot;
    return cl;
}

// one draft row through the layer (K/V and indexer row written) and the head mixer: R and head_mixed.  s.R holds the row's sum of the input projections
void mtp_schicht(Shadow& s, const Weights& Wm, const QsaCells& cl, cudaStream_t cs) {
    const Layer& L = Wm.mtp;
    const int T = 1;
    s.pdl_run = s.pdl && mtp_pdl();   // FLE_BASALT_MTP_PDL
    mtp_attn_mix(s, L, T, cs);
    qsa_mid_x(s, L, s.mq, cl, true);
    ffn_part(s, L, true);
    K::PdlScope ps(s.pdl_run && kombi_pdl());   // after the combine, as run_step's head read
    s.pdl_run = false;
    K::HcFusedArgs h;
    h.n_embd = N; h.T = T; h.R = s.R; h.R_out = s.R; h.apply = true; h.bo_prev = s.moe_out; h.inj_prev = s.inj2;
    h.w_norm = Wm.nextn.head.norm;
    h.w_down = (const uint16_t*) Wm.nextn.head.down.key; h.w_up = (const uint16_t*) Wm.nextn.head.up.key;
    h.eps = EPS; h.lo = s.lo; h.rs = s.rs; h.mixed = s.head_mixed; h.xn = s.xn;
    K::hc_fused_read(h, cs);
}

// FLE_BASALT_FRUEH: where the parts of the staged words lie (int32 words)
struct FruehLage {
    size_t n_hs, n_hp, satz, emb, h0, tab, leer, alle;
};
FruehLage frueh_lage(const Shadow& s) {
    FruehLage l;
    l.n_hs = s.hs.size(); l.n_hp = s.hp.size(); l.satz = l.n_hs + l.n_hp + 2;
    l.emb = l.satz; l.h0 = l.emb + (size_t) MT * N; l.tab = l.h0 + D; l.leer = l.tab + (size_t) MT * l.satz; l.alle = l.leer + MT;
    return l;
}
void frueh_satz(Shadow& s, int T, const int32_t* pos, uint32_t* to) {   // the words mtp_rows_in uploads for T rows
    mtp_fill_rows(s, T, pos);
    std::memcpy(to, s.hs.data(), s.hs.size() * 4);
    std::memcpy(to + s.hs.size(), s.hp.data(), s.hp.size() * 4);
    std::memcpy(to + s.hs.size() + s.hp.size(), s.h_pos0.data(), 8);
}

// the catch-up's rows from the staged words: K / V and indexer cells, the indexer state appended (snapshot in w_snap, raw keys in w_raw), as fle_basalt_mtp_catchup computes them.
// h_rows: the window's h rows (device), one behind the other
void frueh_nachhol(Shadow& s, const Weights& Wm, const float* h_rows, cudaStream_t cs) {
    const FruehLage l = frueh_lage(s);
    const int T = s.fr.T;
    KopfArgs k{};
    k.seg[0] = KopfSeg{(void*) s.step, 0, (int32_t) l.n_hs};
    k.seg[1] = KopfSeg{(void*) s.pos, (int32_t) l.n_hs, (int32_t) l.n_hp};
    k.seg[2] = KopfSeg{(void*) s.d_pos0, (int32_t) (l.n_hs + l.n_hp), 2};
    k.seg[3] = KopfSeg{(void*) s.emb, (int32_t) l.emb, T * N};
    kopf_scatter_kernel<<<dim3(8, 4), 256, 0, cs>>>(s.fr.dev, k);
    CK(cudaGetLastError());
    int32_t pos[MT];
    const float* hr[MT];
    for (int t = 0; t < T; ++t) {
        pos[t] = s.fr.P + t;
        hr[t] = t == 0 ? (const float*) (s.fr.dev + l.h0) : h_rows + (size_t) (t - 1) * D;
    }
    mtp_rows_in(s, Wm, T, pos, nullptr, hr, cs, false);
    s.T = T;
    s.dbl = false;
    mtp_attn_mix(s, Wm.mtp, T, cs);
    QsaCells cl = mtp_cells(s.fr.cells);
    cl.raw = s.mq.w_raw; cl.snap = s.mq.w_snap; cl.kv_only = true;
    qsa_mid_x(s, Wm.mtp, s.mq, cl, true);
    s.T = 1;
}

bool frueh_gleiche_zellen(const fle_basalt_cells& a, const fle_basalt_cells& b) {
    return a.k[0] == b.k[0] && a.v[0] == b.v[0] && a.idx[0] == b.idx[0] && a.kv_row_bytes == b.kv_row_bytes && a.idx_row_bytes == b.idx_row_bytes && a.rot == b.rot;
}

// the catch-up FLE asks for ran behind the window: take it over (the state is then the one after fle_basalt_mtp_catchup)
bool frueh_nachhol_da(Shadow& s, const fle_basalt_mtp_rows_args* a) {
    auto& f = s.fr;
    if (f.stufe != 1) {   // (2: the row behind the last catch-up was never asked for; its indexer state is the one of an open catch-up, as mq_win_rows says)
        f.stufe = 0;
        return false;
    }
    const FruehLage l = frueh_lage(s);
    bool gut = !f.offen && a->rebuild == 0 && a->n_rows == f.T && a->pos[0] == f.P && frueh_gleiche_zellen(a->cells, f.cells) &&
               std::memcmp(f.host + l.emb, a->embd, (size_t) f.T * N * 4) == 0;
    for (int t = 1; gut && t < f.T; ++t) gut = a->h_rows[t] == f.h_fle + (size_t) (t - 1) * D;
    if (!gut) {   // the indexer state is no longer the one of any position: mq_valid is -1, the next call rebuilds it
        f.stufe = 0;
        return false;
    }
    s.mq_valid = s.mq_win_pos0 = f.P;
    s.mq_win_rows = f.T;
    s.mq_chain_n = 0;
    f.stufe = 2;
    ++f.n_nachhol;
    return true;
}

// the first draft row FLE asks for: is it the one the card computed behind the window?  True: the state is the one after that row's layer (R, head_mixed).  False: the state is the one
// after the catch-up; where the wrong row lies on a row of the catch-up, that one runs again
bool frueh_reihe_da(Shadow& s, const Weights& Wm, const fle_basalt_mtp_rows_args* a, cudaStream_t cs) {
    auto& f = s.fr;
    if (f.stufe != 2) {
        f.stufe = 0;
        return false;
    }
    f.stufe = 0;
    for (uint64_t n = 1; (uint32_t) f.pin[16] != f.nr; ++n) {   // (written right behind the window; the host comes later)
        if ((n & 0x3fff) != 0) continue;
        const cudaError_t q = cudaStreamQuery(cs);
        if (q == cudaErrorNotReady) continue;
        CK(q);
        if ((uint32_t) f.pin[16] != f.nr) throw std::runtime_error("the draw ahead ended without its word");
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    const int P = a->pos[0], P_vor = f.P + f.pin[0] + 1;
    const bool stand = a->rebuild == 0 && s.mq_win_rows == f.T && s.mq_win_pos0 == f.P && s.mq_valid == f.P && frueh_gleiche_zellen(a->cells, f.cells);
    if (stand && P == P_vor && f.pin[2] >= 0 && a->token_p1 == f.pin[1] + 1) {
        std::swap(s.mq.w_snap, f.snap);   // the chain's snapshot: the tail in front of its first row
        std::swap(s.mq.w_raw, f.raw);
        s.mq_valid = s.mq_chain_pos0 = P;
        s.mq_win_rows = 0;
        s.mq_chain_n = 1;
        ++f.n_treffer;
        f.punkte = std::min(f.punkte + 1, 16);
        if (cudaStreamQuery(cs) == cudaSuccess) ++f.n_fertig;   // the card had nothing left to do when the host came
        return true;
    }
    ++f.n_fehl;
    if (stand && P == P_vor && f.pin[2] < 0 && a->token_p1 == f.pin[1] + 1) ++f.n_ohne;   // the right token, but no embedding row of it on the card
    f.punkte -= 4;
    if (f.punkte < -32) { f.pause = 512; f.punkte = 0; }
    if (stand && P_vor < P) {
        mtp_commit(s, Wm, f.P, 1, 0, cs);   // the tail back to the first position
        frueh_nachhol(s, Wm, f.h_fle, cs);
    }
    return false;
}

int mtp_check(fle_basalt_ctx* ctx, const fle_basalt_mtp_rows_args* a, int max_rows) {
    if (ctx == nullptr || a == nullptr || a->n_rows < 1 || a->n_rows > max_rows || a->pos == nullptr || a->embd == nullptr || a->h_rows == nullptr) return FLE_BASALT_E_ARG;
    if (ctx->wm == nullptr || ctx->wm->mtp.il < 0) return fail("mtp: the draft layer is not built (fle_basalt_mtp_init)");
    if (ctx->sh == nullptr) return fail("mtp: the draft rows need the main arena (FLE_BASALT=1 and a first hand-over)");
    const fle_basalt_cells& dc = a->cells;
    const int64_t kv_q8 = (int64_t) NKV * HD / 32 * 34, ix_q8 = (int64_t) 2 * ID / 32 * 34;
    if (dc.kv_row_bytes != kv_q8 || dc.idx_row_bytes != ix_q8 || dc.k[0] == nullptr || dc.v[0] == nullptr || dc.idx[0] == nullptr)
        return fail("mtp: the draft context's cells must be q8_0 (-ctkd q8_0 -ctvd q8_0): rows " + std::to_string(dc.kv_row_bytes) + " / " + std::to_string(dc.idx_row_bytes));
    for (int t = 0; t < a->n_rows; ++t)
        if (a->pos[t] != a->pos[0] + t) return fail("mtp: the rows' positions are not consecutive");
    if (a->pos[0] < 0 || a->pos[0] + a->n_rows > ctx->sh->max_cells) return fail("mtp: position outside the arena");
    return FLE_BASALT_OK;
}

int mtp_finish(Shadow& s, cudaStream_t cs, const char* what, bool warten = true) {   // warten = false: the host has seen the chain's last word
    if (warten) CK(cudaStreamSynchronize(cs));
    CK(cudaGetLastError());
    s.T = 1;
    if (const unsigned long long wa = K::wait_abort_code()) {
        K::wait_abort_clear();
        s.mq_valid = -1; s.mq_win_rows = 0; s.mq_chain_n = 0;
        return fail(std::string("mtp ") + what + ": wait_abort (" + K::wait_abort_text(wa) + ")");
    }
    return FLE_BASALT_OK;
}
}  // namespace

// FLE's shortlist head (fle_mtp_vocab_w: ggml type w_type, [n][2048] on the device, fle_mtp_vocab_ids: ascending token ids on the device), used in place.  n = 0: the full head.
FLE_BASALT_EXPORT int fle_basalt_mtp_vocab(fle_basalt_ctx* ctx, const void* w_dev, const int32_t* ids_dev, int32_t n, int32_t w_type) {
    if (ctx == nullptr || ctx->sh == nullptr || n < 0 || (n > 0 && (w_dev == nullptr || ids_dev == nullptr))) return FLE_BASALT_E_ARG;
    try {
        Shadow& s = *ctx->sh;
        if (n == 0 && ctx->wm != nullptr && ctx->wm->nextn.out_host) return fail("mtp vocab: output.weight is in host memory and there is no shortlist on the device");
        CK(cudaSetDevice(s.gpu));
        if (s.voc_logits) { CK(cudaFree(s.voc_logits)); s.voc_logits = nullptr; }
        if (s.voc_emb) { CK(cudaFree(s.voc_emb)); s.voc_emb = nullptr; }
        if (s.voc_emb16) { CK(cudaFreeHost(s.voc_emb16)); s.voc_emb16 = nullptr; }
        s.voc_w = w_dev; s.voc_ids = ids_dev; s.voc_n = n; s.voc_type = w_type;
        s.voc_rw = w_type == kQ8_0 ? (size_t) (N / 32 * 34) : w_type == kQ4K ? (size_t) (N / 256 * 144) : w_type == kQ5K ? (size_t) (N / 256 * 176) : w_type == kQ6K ? (size_t) (N / 256 * 210) : 0;
        const char* room_env = std::getenv("FLE_MTP_VOCAB_KONTEXT");
        const int room = n > 0 && room_env != nullptr && ctx->wm != nullptr && ctx->wm->nextn.embd_host != nullptr && ctx->wm->nextn.out_w != nullptr && ctx->wm->nextn.out_type == w_type &&
                                 s.voc_rw > 0
                             ? std::max(0, std::min(16384, std::atoi(room_env))) : 0;
        if (s.voc_w_own) { CK(cudaFree(s.voc_w_own)); s.voc_w_own = nullptr; }
        if (s.voc_ids_own) { CK(cudaFree(s.voc_ids_own)); s.voc_ids_own = nullptr; }
        s.voc_base = n; s.voc_room = room; s.voc_next = 0;
        if (n > 0) s.voc_logits = dalloc_zero<float>((size_t) (n + room) * MT);
        if (s.d_tok == nullptr) s.d_tok = dalloc_zero<int32_t>(16 + 8 * FLE_WURF_FEAT);
        // V2c-B: the shortlist's embedding rows on the device (the draft file's token_embd, Q8_0 on the host): 71 MB for 32768 rows
        const Weights* Wm = ctx->wm;
        if (n > 0 && Wm != nullptr && Wm->nextn.embd_host != nullptr) {   // (token_embd on the device: no chain for now)
            std::vector<int32_t> ids((size_t) n);
            CK(cudaMemcpy(ids.data(), ids_dev, (size_t) n * 4, cudaMemcpyDeviceToHost));
            const bool b16 = Wm->nextn.embd_type == kBF16;
            const size_t rb = b16 ? (size_t) N * 2 : (size_t) (N / 32 * 34);   // a row of 2048 (build_mtp checked the type and shape)
            s.voc_re = rb;
            std::vector<uint8_t> rows(b16 ? 0 : (size_t) (n + room) * rb, 0);
            if (b16) CK(cudaHostAlloc((void**) &s.voc_emb16, (size_t) (n + room) * rb, cudaHostAllocDefault));
            uint8_t* to = b16 ? (uint8_t*) s.voc_emb16 : rows.data();
            for (int32_t j = 0; j < n; ++j) {
                if (ids[(size_t) j] < 0 || ids[(size_t) j] >= VOCAB) throw std::runtime_error("shortlist id outside the vocabulary");
                std::memcpy(to + (size_t) j * rb, (const uint8_t*) Wm->nextn.embd_host + (size_t) ids[(size_t) j] * rb, rb);
            }
            if (!b16) {
                s.voc_emb = dalloc_zero<uint8_t>(rows.size());
                CK(cudaMemcpy(s.voc_emb, rows.data(), rows.size(), cudaMemcpyHostToDevice));
            }
            if (room > 0) {
                s.voc_w_own = dalloc_zero<uint8_t>((size_t) (n + room) * s.voc_rw);
                s.voc_ids_own = dalloc_zero<int32_t>((size_t) (n + room));
                CK(cudaMemcpy(s.voc_w_own, w_dev, (size_t) n * s.voc_rw, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(s.voc_ids_own, ids_dev, (size_t) n * 4, cudaMemcpyDeviceToDevice));
                CK(cudaDeviceSynchronize());
                s.voc_w = s.voc_w_own; s.voc_ids = s.voc_ids_own;
                s.voc_in.assign((size_t) VOCAB, 0);
                for (const int32_t id : ids) s.voc_in[(size_t) id] = 1;
                s.voc_ring.assign((size_t) room, -1);
                std::fprintf(stderr, "fle-basalt mtp: shortlist %d rows + room for %d context tokens\n", n, room);
            }
        }
        CK(cudaDeviceSynchronize());   // the uploads above run on the default stream
        s.ek.make(w_type == kQ8_0 && mtp_wurf_b() > 0 ? s.voc_w : nullptr, n, n + room, s.cs);   // FLE_BASALT_MTP_KOPF
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        return fail(std::string("mtp vocab: ") + e.what());
    }
}

FLE_BASALT_EXPORT int fle_basalt_mtp_vocab_add(fle_basalt_ctx* ctx, const int32_t* ids, int32_t k) {
    if (ctx == nullptr || ctx->sh == nullptr || ids == nullptr || k < 0) return FLE_BASALT_E_ARG;
    try {
        Shadow& s = *ctx->sh;
        if (s.voc_room <= 0 || s.voc_w_own == nullptr) return FLE_BASALT_OK;
        CK(cudaSetDevice(s.gpu));
        int neu_von = 0x7fffffff, neu_bis = 0;   // FLE_BASALT_MTP_KOPF: the rows written here (a turn of the ring: all of it)
        // FLE_BASALT_FRUEH: the stream computes the first draft row meanwhile; from pageable memory the copies could wait for it.  (One call a round: the last copies from here are done)
        uint8_t* stau = s.fr.stufe == 2 && s.voc_emb16 == nullptr && 64 + s.voc_re + s.voc_rw <= (size_t) Shadow::STAU_ZEILE ? s.fr.stau : nullptr;
        int n_stau = 0;
        for (int32_t j = 0; j < k; ++j) {
            const int32_t id = ids[j];
            if (id < 0 || id >= VOCAB || s.voc_in[(size_t) id]) continue;
            const int slot = s.voc_next, row = s.voc_base + slot;
            neu_von = std::min(neu_von, row); neu_bis = std::max(neu_bis, row + 1);
            s.voc_next = (s.voc_next + 1) % s.voc_room;
            if (s.voc_ring[(size_t) slot] >= 0) s.voc_in[(size_t) s.voc_ring[(size_t) slot]] = 0;
            s.voc_ring[(size_t) slot] = id; s.voc_in[(size_t) id] = 1;
            const uint8_t* w = (const uint8_t*) ctx->wm->nextn.out_w + (size_t) id * s.voc_rw;
            const uint8_t* e = (const uint8_t*) ctx->wm->nextn.embd_host + (size_t) id * s.voc_re;
            const int32_t* pid = &s.voc_ring[(size_t) slot];
            if (stau != nullptr && n_stau < Shadow::STAU) {
                uint8_t* z = stau + (size_t) n_stau++ * Shadow::STAU_ZEILE;
                std::memcpy(z, pid, 4);
                std::memcpy(z + 64, e, s.voc_re);
                pid = (const int32_t*) z;
                e = z + 64;
                if (ctx->wm->nextn.out_host) { std::memcpy(z + 64 + s.voc_re, w, s.voc_rw); w = z + 64 + s.voc_re; }
            }
            CK(cudaMemcpyAsync(s.voc_w_own + (size_t) row * s.voc_rw, w, s.voc_rw, cudaMemcpyDefault, s.cs));
            if (s.voc_emb16) std::memcpy((uint8_t*) s.voc_emb16 + (size_t) row * s.voc_re, e, s.voc_re);   // no draft step is under way here: each one ends with a sync (mtp_finish)
            else CK(cudaMemcpyAsync(s.voc_emb + (size_t) row * s.voc_re, e, s.voc_re, cudaMemcpyHostToDevice, s.cs));
            CK(cudaMemcpyAsync(s.voc_ids_own + row, pid, 4, cudaMemcpyHostToDevice, s.cs));
            s.voc_n = std::max(s.voc_n, row + 1);
        }
        if (neu_bis > 0) s.ek.zeilen(s.voc_w_own, neu_von, neu_bis, s.cs);
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        return fail(std::string("mtp vocab add: ") + e.what());
    }
}

// FLE_BASALT_FRUEH, part 2 (fle_basalt.h): everything goes onto cs behind the launched window; the host's part of it runs while the window does.
FLE_BASALT_EXPORT int fle_basalt_vorgriff(fle_basalt_ctx* ctx, const fle_basalt_vorgriff_args* v) {
    if (ctx == nullptr || ctx->sh == nullptr || v == nullptr || v->tokens == nullptr || v->embd == nullptr || v->h0 == nullptr || v->h_rows == nullptr) return FLE_BASALT_E_ARG;
    Shadow& s = *ctx->sh;
    auto& f = s.fr;
    const auto nein = [](const char* w) { return fail_code(FLE_BASALT_E_NOT_IMPL, std::string("draw ahead: ") + w); };
    const int T = v->n_rows, P = v->pos;
    if (!f.offen || f.dahinter || T != f.a.n_rows || P != f.a.pos || v->h_rows != f.a.h_rows[0][0]) return nein("no launched window with these rows");
    for (int t = 1; t < T; ++t) if (f.a.h_rows[0][t] != f.a.h_rows[0][0] + (size_t) t * D) return nein("the window's h rows do not follow each other");
    if (ctx->wm == nullptr || ctx->wm->mtp.il < 0 || !s.mq_ready || !mtp_nach()) return nein("no draft layer");
    if (s.mq_chain_n <= 0 || s.mq_win_rows != 0 || s.mq_valid != P || s.mq_chain_pos0 != P) return nein("the draft layer's state is not the one of a chain at this position");
    if (s.voc_n <= 0 || s.voc_emb == nullptr) return nein("no shortlist with its embedding rows on the card");
    if ((v->art != 1 && v->art != 2) || v->top_k < 1 || v->top_k > std::min(32, f.a.n_cand) || (v->art == 1 && !(v->temp > 0.0f))) return nein("another sampler");
    if (P + T + 1 > s.max_cells) return nein("no cell left");
    if (f.pause > 0) { --f.pause; return nein("paused after too many misses"); }
    const FruehLage l = frueh_lage(s);
    if (l.satz > (size_t) D) return nein("the rows' words are longer than a row");
    try {
        const Weights& Wm = *ctx->wm;
        CK(cudaSetDevice(s.gpu));
        cudaStream_t cs = s.cs;
        if (f.pin == nullptr) {
            f.dev = dalloc_zero<uint32_t>(l.alle);
            f.wahl = dalloc_zero<int32_t>(16);
            f.raw = dalloc_zero<float>((size_t) ID * MT); f.snap = dalloc_zero<float>(3 * ID);
            CK(cudaHostAlloc((void**) &f.host, l.alle * 4, cudaHostAllocDefault));
            CK(cudaHostAlloc((void**) &f.kette, 8 * l.satz * 4, cudaHostAllocDefault));
            CK(cudaHostAlloc((void**) &f.stau, (size_t) Shadow::STAU * Shadow::STAU_ZEILE, cudaHostAllocDefault));
            CK(cudaStreamCreateWithFlags(&f.hoch, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&f.ev_hoch, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&f.ev_ende, cudaEventDisableTiming));
            CK(cudaDeviceSynchronize());   // (once) the zeroing runs on the default stream, which the library's streams do not wait for
            void* p = nullptr;
            CK(cudaHostAlloc(&p, 32 * 4, cudaHostAllocDefault));
            std::memset(p, 0, 32 * 4);
            f.pin = (volatile int32_t*) p;
        } else {
            CK(cudaEventSynchronize(f.ev_hoch));   // the last upload from this staging (over since the window before)
        }
        f.T = T; f.P = P; f.h_fle = v->h_rows; f.cells = v->cells;
        int32_t pos[MT];
        for (int t = 0; t < T; ++t) pos[t] = P + t;
        frueh_satz(s, T, pos, f.host);
        std::memcpy(f.host + l.emb, v->embd, (size_t) T * N * 4);
        std::memcpy(f.host + l.h0, v->h0, (size_t) D * 4);
        for (int j = 0; j < T; ++j) {   // the first draft row behind j accepted drafts
            const int32_t pj = P + 1 + j;
            frueh_satz(s, 1, &pj, f.host + l.tab + (size_t) j * l.satz);
        }
        for (int t = 0; t < MT; ++t) f.host[l.leer + t] = (uint32_t) -1;   // no row kept
        // page-locked, on a stream of its own, beside the window.  Nothing pageable goes onto cs here: the driver may wait for the stream before it stages such a copy (NVIDIA, CUDA
        // Runtime API, "API synchronization behavior"), and the stream holds the window
        CK(cudaMemcpyAsync(f.dev, f.host, l.alle * 4, cudaMemcpyHostToDevice, f.hoch));
        CK(cudaEventRecord(f.ev_hoch, f.hoch));

        CK(cudaEventRecord(f.ev_ende, cs));   // the window's outputs end here
        if (s.commit_neben && s.cm != nullptr) { CK(cudaEventRecord(s.ev_cfork, cs)); f.gabel_da = true; }
        f.dahinter = true;
        // from here on the indexer state on the card is not the one of a position the host knows: fle_basalt_mtp_catchup / _step say so again when they take the rows over
        s.mq_valid = -1; s.mq_win_rows = 0; s.mq_chain_n = 0;
        CK(cudaStreamWaitEvent(cs, f.ev_hoch, 0));

        Vorwahl w{};
        w.T = T; w.k = v->top_k; w.pos = P; w.wurf = v->art == 1; w.top_p = v->top_p; w.temp = v->art == 1 ? v->temp : 1.0f;
        for (int t = 0; t < T; ++t) { w.tok[t] = v->tokens[t]; w.key[t] = fle_wurf_key(v->seed, v->n + (uint64_t) t); }
        ++f.nr;
        vorwahl_kernel<<<1, 1024, 0, cs>>>(s.kand_out, w, s.voc_ids, std::min(s.voc_base, s.voc_n), s.voc_n, f.wahl, f.pin, f.nr);
        CK(cudaGetLastError());
        mtp_commit(s, Wm, P, 1, 0, cs, (const int32_t*) f.dev + l.leer);   // the chain that drafted this window undone: tail only
        frueh_nachhol(s, Wm, v->h_rows, cs);
        mtp_commit(s, Wm, P, T, 0, cs, f.wahl + 8);           // the accepted rows kept, as the first draft step does
        Vorlage vl;
        vl.l = MtpLage{(const int32_t*) f.dev + l.tab, s.step, s.pos, s.d_pos0, (int) l.n_hs, (int) l.n_hp};
        vl.stride = (int) l.satz; vl.emb8 = s.voc_emb; vl.h = v->h_rows; vl.emb = s.emb; vl.R = s.R;
        vorlage_kernel<<<(D + 255) / 256, 256, 0, cs>>>(f.wahl, vl);
        CK(cudaGetLastError());
        const int32_t p1 = P + 1;   // (not read: the words are on the card)
        const float* hr[1] = {s.R};
        mtp_rows_in(s, Wm, 1, &p1, nullptr, hr, cs, false);
        s.T = 1;
        s.dbl = false;
        QsaCells cl = mtp_cells(f.cells);
        cl.raw = f.raw; cl.snap = f.snap;
        mtp_schicht(s, Wm, cl, cs);
        CK(cudaGetLastError());
        f.stufe = 1;
        ++f.n_start;
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {   // the window itself is not touched; whatever of the rest is on the stream ends before the next call's work
        s.T = 1; s.dbl = false; s.pdl_run = false;
        s.mq_valid = -1; s.mq_win_rows = 0; s.mq_chain_n = 0;
        f.stufe = 0;
        f.pause = 1 << 30;
        return fail(std::string("draw ahead: ") + e.what());
    }
}

// The catch-up: n_rows rows at pos[0].. (the verified tokens, the target's h rows): K/V and indexer rows of layer 40 into the draft cells, the indexer state of the layer
// advanced as a window (committed at the next step).  No outputs.
FLE_BASALT_EXPORT int fle_basalt_mtp_catchup(fle_basalt_ctx* ctx, const fle_basalt_mtp_rows_args* a) {
    if (const int rc = mtp_check(ctx, a, MT)) return rc;
    try {
        const double t0 = now_ms();
        Shadow& s = *ctx->sh;
        const Weights& Wm = *ctx->wm;
        CK(cudaSetDevice(s.gpu));
        cudaStream_t cs = s.cs;
        mtp_alloc(s);
        const int T = a->n_rows, P = a->pos[0];
        if (s.fr.offen) { fenster_weg(ctx); }   // FLE_BASALT_FRUEH: FLE goes on without the window that was launched
        if (frueh_nachhol_da(s, a)) {
            ++s.n_mtp_catchup;
            s.ms_mtp_catchup += now_ms() - t0;
            return FLE_BASALT_OK;
        }
        const bool nach = mtp_nach() && s.mq_chain_n > 0;   // FLE_BASALT_MTP_NACH
        mtp_bring_to(s, Wm, a->cells, P, a->rebuild != 0, cs);
        mtp_rows_in(s, Wm, T, a->pos, a->embd, a->h_rows, cs, true, nach ? s.ev_nach : nullptr);
        s.T = T;
        s.dbl = false;
        mtp_attn_mix(s, Wm.mtp, T, cs);
        QsaCells cl;
        cl.k = a->cells.k[0]; cl.v = a->cells.v[0]; cl.idx = a->cells.idx[0]; cl.kv_row_bytes = a->cells.kv_row_bytes; cl.idx_row_bytes = a->cells.idx_row_bytes;
        cl.fq8 = true; cl.rot = a->cells.rot;
        cl.raw = s.mq.w_raw; cl.snap = s.mq.w_snap; cl.kv_only = true;
        qsa_mid_x(s, Wm.mtp, s.mq, cl, true);
        s.mq_win_pos0 = P;
        s.mq_win_rows = T;
        if (nach) {   // the caller may write its rows again; a wait_abort of these kernels shows at the next step
            CK(cudaGetLastError());
            s.T = 1;
            cudaError_t q;
            while ((q = cudaEventQuery(s.ev_nach)) == cudaErrorNotReady) {}
            CK(q);
            ++s.n_mtp_nach;
        } else if (const int rc = mtp_finish(s, cs, "catch-up")) return rc;
        ++s.n_mtp_catchup;
        s.ms_mtp_catchup += now_ms() - t0;
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        if (ctx->sh) { ctx->sh->T = 1; ctx->sh->mq_valid = -1; ctx->sh->mq_win_rows = 0; ctx->sh->mq_chain_n = 0; }
        return fail(std::string("mtp catch-up: ") + e.what());
    }
}

// Prefill stage 5 (API 10): the draft context's prompt ubatch (n_rows > 8, no outputs) through the prompt chain's buffers: K / V and the indexer of the draft layer for every
// row (fle_prompt.cu prompt_mtp_rows), the layer's indexer state advanced to pos[0] + n_rows (committed, no window).  FLE_BASALT_E_NOT_IMPL: no prompt chain (FLE's graph).
FLE_BASALT_EXPORT int fle_basalt_mtp_prompt(fle_basalt_ctx* ctx, const fle_basalt_mtp_rows_args* a) {
    if (ctx == nullptr || a == nullptr || a->n_rows < 1 || a->pos == nullptr || a->embd == nullptr || a->h_rows == nullptr) return FLE_BASALT_E_ARG;
    if (ctx->wm == nullptr || ctx->wm->mtp.il < 0 || ctx->sh == nullptr) return fail("mtp prompt: the draft layer or the main arena is missing");
    try {
        const double t0 = now_ms();
        Shadow& s = *ctx->sh;
        const Weights& Wm = *ctx->wm;
        CK(cudaSetDevice(s.gpu));
        cudaStream_t cs = s.cs;
        if (s.prompt == nullptr) return fail_code(FLE_BASALT_E_NOT_IMPL, "mtp prompt: no prompt chain yet");
        const int T = a->n_rows, P = a->pos[0];
        if (P < 0 || P + T > s.max_cells) return fail("mtp prompt: positions outside the arena");
        fenster_weg(ctx);
        s.fr.stufe = 0;
        commit_join(s);
        mtp_alloc(s);
        mtp_bring_to(s, Wm, a->cells, P, a->rebuild != 0, cs);
        MtpPromptIo io;
        io.L = &Wm.mtp; io.nx = &Wm.nextn;
        io.idx_tail = s.mq.idx_tail; io.idx_dead = s.mq.idx_dead; io.idx_pooled = s.mq.idx_pooled; io.idx_block_pos = s.mq.idx_block_pos;
        io.k = a->cells.k[0]; io.v = a->cells.v[0]; io.idx = a->cells.idx[0]; io.kv_row_bytes = a->cells.kv_row_bytes; io.idx_row_bytes = a->cells.idx_row_bytes;
        io.rot = a->cells.rot; io.max_cells = s.max_cells; io.S = s.S;
        prompt_mtp_rows(*s.prompt, io, P, T, a->embd, a->h_rows, a->embd_type == 1, a->embd_id);
        s.mq_valid = P + T;
        s.mq_win_rows = 0;
        s.mq_chain_n = 0;
        if (const int rc = mtp_finish(s, cs, "prompt")) return rc;
        ++s.n_mtp_catchup;
        s.ms_mtp_catchup += now_ms() - t0;
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        if (ctx->sh) { ctx->sh->T = 1; ctx->sh->mq_valid = -1; ctx->sh->mq_win_rows = 0; ctx->sh->mq_chain_n = 0; }
        return fail(std::string("mtp prompt: ") + e.what());
    }
}

// A draft step: one row (token at pos[0], h row = the pending target row or the previous step's h_nextn): the full layer with its K/V and indexer row written, the head mixer,
// the shortlist head (logits_dev: the n_vocab row, shortlist values at their ids, -inf elsewhere, as FLE's graph) and h_nextn = R (h_dev).
FLE_BASALT_EXPORT int fle_basalt_mtp_step(fle_basalt_ctx* ctx, const fle_basalt_mtp_rows_args* a) {
    if (const int rc = mtp_check(ctx, a, 1)) return rc;
    if (a->logits_dev == nullptr || a->h_dev == nullptr || a->logits_stride < VOCAB) return FLE_BASALT_E_ARG;
    try {
        const double t0 = now_ms();
        Shadow& s = *ctx->sh;
        const Weights& Wm = *ctx->wm;
        CK(cudaSetDevice(s.gpu));
        cudaStream_t cs = s.cs;
        mtp_alloc(s);
        const int T = 1, P = a->pos[0];
        if (s.fr.offen) { fenster_weg(ctx); }   // FLE_BASALT_FRUEH
        if (s.fr.t_fenster > 0) s.fr.luecke(s.fr.ms_vor, s.fr.n_vor, t0 - s.fr.t_fenster);
        s.fr.t_fenster = 0;
        const bool vorab = frueh_reihe_da(s, Wm, a, cs);   // the layer of this row ran behind the window: go on with the head
        float* snap = s.tail_snap;   // a further step of the open chain: scratch
        if (!vorab && (a->rebuild != 0 || s.mq_win_rows > 0 || s.mq_chain_n == 0 || P != s.mq_chain_pos0 + s.mq_chain_n)) {
            mtp_bring_to(s, Wm, a->cells, P, a->rebuild != 0, cs);
            snap = s.mq.w_snap;      // the first step: the tail before it (the next catch-up starts from it)
            s.mq_chain_pos0 = P;
            s.mq_chain_n = 0;
        }
        const int n_chain = a->n_chain > 1 && a->n_chain <= 8 && a->chain_tokens != nullptr && s.voc_n > 0 && (s.voc_emb != nullptr || s.voc_emb16 != nullptr) && P + a->n_chain <= s.max_cells
                                ? a->n_chain : 0;
        const bool wurf = a->wurf_inv_td > 0.0f && a->chain_feat != nullptr;
        const size_t nhs = s.hs.size(), nhp = s.hp.size(), stride = nhs + nhp + 2;
        if (n_chain > 1) {   // V2c-B: the later steps' step / pos / d_pos0 rows on the device in one copy (the chain then needs no host wait)
            if (s.h_chain_in.size() != 8 * stride) {
                s.h_chain_in.assign(8 * stride, 0);
                if (s.d_chain_in) CK(cudaFree(s.d_chain_in));
                s.d_chain_in = dalloc_zero<int32_t>(8 * stride);
            }
            for (int i = 1; i < n_chain; ++i) {
                const int32_t pi = P + i;
                mtp_fill_rows(s, 1, &pi);
                int32_t* dst = s.h_chain_in.data() + (size_t) i * stride;
                std::copy(s.hs.begin(), s.hs.end(), dst);
                std::copy(s.hp.begin(), s.hp.end(), dst + nhs);
                dst[nhs + nhp] = s.h_pos0[0];
                dst[nhs + nhp + 1] = s.h_pos0[1];
            }
            const int32_t* ein = s.h_chain_in.data();
            if (vorab && s.fr.kette != nullptr) {   // the stream may still be busy with this row's layer: page-locked, so that the host goes on (the last copy from here is a round old)
                std::copy(s.h_chain_in.begin(), s.h_chain_in.end(), s.fr.kette);
                ein = s.fr.kette;
            }
            CK(cudaMemcpyAsync(s.d_chain_in, ein, 8 * stride * 4, cudaMemcpyHostToDevice, cs));
        }
        if (!vorab) mtp_rows_in(s, Wm, T, a->pos, a->embd, a->h_rows, cs);
        s.T = T;
        s.dbl = false;
        QsaCells cl;
        cl.k = a->cells.k[0]; cl.v = a->cells.v[0]; cl.idx = a->cells.idx[0]; cl.kv_row_bytes = a->cells.kv_row_bytes; cl.idx_row_bytes = a->cells.idx_row_bytes;
        cl.fq8 = true; cl.rot = a->cells.rot;
        int k_row = 0;       // the chain's step the row belongs to (the noise of its draw)
        bool zwei = false;   // the row's logits come from the two-stage head
        // one row: the layer (K/V and indexer row written), the head mixer, the head into the shortlist logits (or, without a shortlist, the full row)
        auto row = [&](float* full_out) {
            if (!(vorab && k_row == 0)) {   // FLE_BASALT_FRUEH: the first row's layer is done
                mtp_schicht(s, Wm, cl, cs);
                ++s.mq_chain_n;
            }
            zwei = s.ek.grob != nullptr && wurf && mtp_wurf_b() > 0 && n_chain > 1 && !(k_row == 0 && mtp_zeile(n_chain));   // FLE_BASALT_MTP_KOPF
            K::PdlScope pk(zwei && s.pdl && mtp_pdl(), true);   // the quantizer plain, the screen and the exact rows its programmatic dependents
            K::native_quantize_q8_1(s.head_mixed, s.xq, N, T, cs);
            if (zwei) s.ek.run(s.voc_w, s.xq, s.voc_logits, s.voc_ids, s.voc_n, a->wurf_seed != FLE_WURF_OHNE ? a->wurf_inv_td : 1.0f, fle_wurf_key(a->wurf_seed, a->wurf_n + (uint64_t) k_row),
                               a->wurf_seed != FLE_WURF_OHNE, cs);
            else if (s.voc_n > 0) K::native_mmvq(s.voc_type, s.voc_w, s.xq, s.voc_logits, N, s.voc_n, T, cs);
            else K::native_mmvq(Wm.nextn.out_type, Wm.nextn.out_w, s.xq, full_out, N, VOCAB, T, cs);
        };
        cl.snap = snap;
        row(s.mtp_lrow);
        const bool zeile = mtp_zeile(n_chain);
        if (s.voc_n > 0 && zeile) {
            mtp_fill_kernel<<<(unsigned) ((VOCAB + 255) / 256), 256, 0, cs>>>(s.mtp_lrow, (long long) VOCAB, -INFINITY);
            mtp_scatter_kernel<<<(unsigned) ((s.voc_n + 255) / 256), 256, 0, cs>>>(s.voc_logits, s.voc_ids, s.voc_n, s.mtp_lrow);
        }
        if (zeile) CK(cudaMemcpyAsync(a->logits_dev, s.mtp_lrow, (size_t) VOCAB * 4, cudaMemcpyDefault, cs));   // FLE's output tensors: device or pinned host
        CK(cudaMemcpyAsync(a->h_dev, s.R, (size_t) D * 4, cudaMemcpyDefault, cs));
        // V2c-B: the rest of the chain on the device (FLE's greedy draft without penalties): argmax over the shortlist, the token's embedding row from the device table,
        // h = this row's R, the next row at P + i; chain_tokens = the n_chain drafts (the first one FLE also takes from the logits row above)
        const int wort = wurf ? mtp_wort() : 0;   // FLE_BASALT_MTP_WORT
        if (n_chain > 1) {
            cl.snap = s.tail_snap;   // further steps of the chain: scratch (the snapshot of the first step stays)
            const float* hr0[1] = {s.R};
            auto pick = [&](int k) {
                if (wurf && mtp_wurf_b() > 0) {
                    ++s.wort_nr;
                    K::PdlScope pw(zwei && k > 0 && s.pdl && mtp_pdl());   // after the head's exact rows (the first step's copies lie between them)
                    K::launch_pdl(mtp_wurf_teil_kernel, dim3((unsigned) mtp_wurf_b()), dim3(256), 0, cs, (const float*) s.voc_logits, s.voc_ids, s.voc_n, s.d_tok, k, a->wurf_inv_td,
                                  fle_wurf_key(a->wurf_seed, a->wurf_n + (uint64_t) k), (float*) (s.d_tok + 16), a->wurf_seed != FLE_WURF_OHNE, (WurfTeil*) s.wurf_teil, s.wurf_da,
                                  wort != 0 ? s.h_tok_pin : (int32_t*) nullptr, s.wort_nr);
                    CK(cudaGetLastError());
                }
                else if (wurf) mtp_wurf_kernel<<<1, 1024, 0, cs>>>(s.voc_logits, s.voc_ids, s.voc_n, s.d_tok, k, a->wurf_inv_td, fle_wurf_key(a->wurf_seed, a->wurf_n + (uint64_t) k), (float*) (s.d_tok + 16), a->wurf_seed != FLE_WURF_OHNE);
                else mtp_argmax_kernel<<<1, 1024, 0, cs>>>(s.voc_logits, s.voc_ids, s.voc_n, s.d_tok, k);
            };
            const bool halt = wurf && a->chain_weiter != nullptr && a->chain_got != nullptr;
            const size_t n_tok = 16 + 8 * FLE_WURF_FEAT;
            if ((halt || wort != 0) && s.h_tok_pin == nullptr) {
                CK(cudaHostAlloc((void**) &s.h_tok_pin, (size_t) (WURF_WORT + 16) * 4, cudaHostAllocDefault));   // (the device writes it at the same address: unified addressing)
                std::memset(s.h_tok_pin, 0, (size_t) (WURF_WORT + 16) * 4);
                CK(cudaEventCreateWithFlags(&s.ev_tok, cudaEventDisableTiming));
            }
            int n_got = n_chain;
            for (int i = 1; i < n_chain; ++i) {
                pick(i - 1);
                const uint32_t nr = s.wort_nr;
                if (halt && wort == 0) {
                    CK(cudaMemcpyAsync(s.h_tok_pin, s.d_tok, n_tok * 4, cudaMemcpyDeviceToHost, cs));
                    CK(cudaEventRecord(s.ev_tok, cs));
                }
                const int32_t pi = P + i;
                const int32_t* src = s.d_chain_in + (size_t) i * stride;
                if (mtp_ein() && nhs + nhp + 2 <= (size_t) N) {
                    const MtpLage lage{src, s.step, s.pos, s.d_pos0, (int) nhs, (int) nhp};
                    mtp_embd_lage_kernel<<<(N + 255) / 256, 256, 0, cs>>>(s.voc_emb, s.voc_emb16, s.d_tok, i - 1, s.emb, lage);
                } else {
                if (s.voc_emb16) mtp_embd_bf16_kernel<<<(N + 255) / 256, 256, 0, cs>>>(s.voc_emb16, s.d_tok, i - 1, s.emb);
                else mtp_embd_q8_kernel<<<(N + 255) / 256, 256, 0, cs>>>(s.voc_emb, s.d_tok, i - 1, s.emb);
                CK(cudaMemcpyAsync(s.step, src, nhs * 4, cudaMemcpyDeviceToDevice, cs));
                CK(cudaMemcpyAsync(s.pos, src + nhs, nhp * 4, cudaMemcpyDeviceToDevice, cs));
                CK(cudaMemcpyAsync(s.d_pos0, src + nhs + nhp, 8, cudaMemcpyDeviceToDevice, cs));
                }
                mtp_rows_in(s, Wm, T, &pi, nullptr, hr0, cs, false);
                if (halt) {   // the cheap inputs of the next row are already queued: they cover the host's answer
                    if (wort != 0) {
                        wurf_warten(s.h_tok_pin, nr, cs);
                        ++s.n_mtp_wort;
                    } else {
                    cudaError_t q;
                    while ((q = cudaEventQuery(s.ev_tok)) == cudaErrorNotReady) {}
                    CK(q);
                    }
                    if (a->chain_weiter((const float*) (s.h_tok_pin + 16), i) == 0) { n_got = i; break; }
                }
                k_row = i;
                row(nullptr);
            }
            if (a->chain_got != nullptr) *a->chain_got = n_got;
            if (n_got == n_chain) pick(n_chain - 1);
            if (s.h_tok.size() < 16 + 8 * FLE_WURF_FEAT) s.h_tok.assign(16 + 8 * FLE_WURF_FEAT, 0);
            if (wort == 0) CK(cudaMemcpyAsync(s.h_tok.data(), s.d_tok, (wurf ? 16 + 8 * FLE_WURF_FEAT : 16) * 4, cudaMemcpyDeviceToHost, cs));
            else if (wort >= 2 && n_got == n_chain) { wurf_warten(s.h_tok_pin, s.wort_nr, cs); ++s.n_mtp_wort; }
        }
        // FLE_BASALT_MTP_WORT=2: every output of this call was written in front of the last draw's word.  What a stopped chain left on the stream (the inputs of a row that is not
        // computed) touches this library's scratch only; the next entry follows it on the same stream.  With the embedding rows in host memory (BF16) the host changes rows the stream
        // may still read: wait as before.
        const bool warten = !(n_chain > 1 && wort >= 2 && s.voc_emb16 == nullptr);
        if (const int rc = mtp_finish(s, cs, "step", warten)) return rc;
        if (n_chain > 1 && wort != 0) std::copy(s.h_tok_pin, s.h_tok_pin + 16 + 8 * FLE_WURF_FEAT, s.h_tok.begin());
        if (n_chain > 0) {
            for (int i = 0; i < n_chain; ++i) a->chain_tokens[i] = s.h_tok[(size_t) i];
            if (wurf) std::memcpy(a->chain_feat, s.h_tok.data() + 16, (size_t) n_chain * FLE_WURF_FEAT * 4);
            ++s.n_mtp_chain;
        }
        ++s.n_mtp_step;
        s.fr.t_kette = now_ms();
        s.ms_mtp_step += s.fr.t_kette - t0;
        return FLE_BASALT_OK;   // chain_tokens filled only when the chain ran (the caller pre-fills -1)
    } catch (const std::exception& e) {
        if (ctx->sh) { ctx->sh->T = 1; ctx->sh->mq_valid = -1; ctx->sh->mq_win_rows = 0; ctx->sh->mq_chain_n = 0; ctx->sh->pdl_run = false; }
        return fail(std::string("mtp step: ") + e.what());
    }
}

FLE_BASALT_EXPORT int fle_basalt_shadow_stats(fle_basalt_ctx* ctx, char* buf, size_t n) {
    if (ctx == nullptr || buf == nullptr || n == 0) return FLE_BASALT_E_ARG;
    if (ctx->sh == nullptr) { std::snprintf(buf, n, "shadow: no handover yet"); return FLE_BASALT_OK; }
    const Shadow& s = *ctx->sh;
    std::snprintf(buf, n, "arena: %lld cells, %llu handovers (mean %.2f ms), %llu steps (mean %.2f ms), %llu write-backs (mean %.2f ms), %llu windows (mean %.2f ms), %llu commits (%llu partial, mean %.2f ms), %s apply",
                  (long long) s.max_cells,
                  (unsigned long long) s.n_handover, s.n_handover ? s.ms_handover / s.n_handover : 0.0, (unsigned long long) s.n_step,
                  s.n_step ? s.ms_step / s.n_step : 0.0, (unsigned long long) s.n_writeback, s.n_writeback ? s.ms_writeback / s.n_writeback : 0.0,
                  (unsigned long long) s.n_window, s.n_window ? s.ms_window / s.n_window : 0.0, (unsigned long long) s.n_commit, (unsigned long long) s.n_commit_partial,
                  s.n_commit ? s.ms_commit / s.n_commit : 0.0, s.explicit_apply ? "explicit" : "fused");
    if (s.n_wait > 0) {   // S6
        const size_t used = std::strlen(buf);
        if (used < n) std::snprintf(buf + used, n - used, ", %llu windows rolled back after wait_abort, %llu reruns", (unsigned long long) s.n_wait, (unsigned long long) s.n_retry);
    }
    {
        const size_t l = std::strlen(buf);
        const double nw = (double) (s.n_window + s.n_step);
        if (l + 240 < n && nw > 0)
            std::snprintf(buf + l, n - l, "; GPU time of the chain %.3f ms, host time to enqueue it %.3f ms (per call, mean); CUDA graphs: %llu captured, %llu launches", s.ms_gpu / nw, s.ms_launch / nw,
                          (unsigned long long) s.n_graph_capture, (unsigned long long) s.n_graph_launch);
    }
    if (s.n_kand > 0 || s.n_kopf > 0) {   // V2f
        const size_t l = std::strlen(buf);
        if (l + 120 < n)
            std::snprintf(buf + l, n - l, "; V2f: %llu candidate rows, %llu bundled heads", (unsigned long long) s.n_kand, (unsigned long long) s.n_kopf);
        const size_t l2 = std::strlen(buf);
        if (s.vh.n_win > 0 && l2 + 120 < n)
            std::snprintf(buf + l2, n - l2, "; two-stage head (%d bits): %llu windows, whole rows asked for %llu times, widest deviation %.2f of %.1f sigma, %llu lists rebuilt", s.vh.bits(), (unsigned long long) s.vh.n_win,
                          (unsigned long long) s.vh.n_whole, s.vh.weit * s.vh.sigma(), s.vh.sigma(), (unsigned long long) s.vh.n_neu);
    }
    if (s.n_mtp_chain > 0) {   // the draft layer's levers
        const size_t l = std::strlen(buf);
        if (l + 120 < n)
            std::snprintf(buf + l, n - l, "; draft: %d draw blocks, %llu draws by word, %llu catch-ups not waited for", mtp_wurf_b(), (unsigned long long) s.n_mtp_wort,
                          (unsigned long long) s.n_mtp_nach);
        const size_t l2 = std::strlen(buf);
        if (s.ek.grob != nullptr && l2 + 120 < n) {
            const K::Q80wStand st = s.ek.stand();
            float w = 0.0f;
            std::memcpy(&w, &st.worst, 4);
            std::snprintf(buf + l2, n - l2, ", head on %d bits: %.0f exact rows a step, widest %.2f of %.1f sigma", EntwurfKopf::bits(), st.n ? (double) st.genau / st.n : 0.0,
                          w * EntwurfKopf::sigma(), EntwurfKopf::sigma());
        }
    }
    if (s.n_window > 0) {   // V2w: the device wait in front of a window (holds the commit when it runs there) and the commits beside the draft
        const size_t l = std::strlen(buf);
        if (l + 160 < n)
            std::snprintf(buf + l, n - l, "; V2w: device wait before a window %.3f ms (mean per call), %llu commits beside the draft, %llu joins", s.ms_wsync / (double) (s.n_window + s.n_step),
                          (unsigned long long) s.n_commit_neben, (unsigned long long) s.n_cjoin);
    }
    if (s.fr.n_vor > 0) {   // the host between the card's phases, and FLE_BASALT_FRUEH
        const auto& f = s.fr;
        const size_t l = std::strlen(buf);
        if (l + 200 < n)
            std::snprintf(buf + l, n - l, "; host between window's end and draft call %.3f ms, between chain's end and window launch %.3f ms (mean)", f.ms_vor / (double) f.n_vor,
                          f.n_nach ? f.ms_nach / (double) f.n_nach : 0.0);
        const size_t l2 = std::strlen(buf);
        if (f.n_fenster > 0 && l2 + 400 < n)
            std::snprintf(buf + l2, n - l2, "; ahead: %llu windows launched (%llu taken, %llu dropped, %llu of them for other rows), %llu draws ahead (%llu catch-ups taken, first draft row %llu right / %llu wrong, "
                          "%llu of these outside the shortlist; %llu times the card was done before the host came)", (unsigned long long) f.n_fenster, (unsigned long long) f.n_genommen,
                          (unsigned long long) f.n_weg, (unsigned long long) f.n_anders, (unsigned long long) f.n_start, (unsigned long long) f.n_nachhol, (unsigned long long) f.n_treffer,
                          (unsigned long long) f.n_fehl, (unsigned long long) f.n_ohne, (unsigned long long) f.n_fertig);
    }
    return FLE_BASALT_OK;
}

// ---------------------------------------------------------------------------------------------------------------- check of the hand-over kernels
// Random data through the real kernels, compared bit for bit with host references: GDN transposition, conv copy (memcpy), K/V f16 -> int8-64, indexer raw f16 -> f32.
FLE_BASALT_EXPORT int fle_basalt_check_handover(int gpu, char* msg, size_t msg_len) {
    auto say = [&](const char* fmt, auto... args) { if (msg && msg_len) std::snprintf(msg, msg_len, fmt, args...); };
    try {
        CK(cudaSetDevice(gpu));
        cudaStream_t st;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        uint64_t rng = 0x243F6A8885A308D3ull;
        auto rnd = [&]() { rng = rng * 6364136223846793005ull + 1442695040888963407ull; return (float) ((rng >> 40) & 0xffffff) / (float) 0x800000 - 1.0f; };
        int bad = 0;
        // 1. GDN transposition
        {
            std::vector<float> in(GDN_S_FLOATS), want(GDN_S_FLOATS), got(GDN_S_FLOATS);
            for (float& v : in) v = rnd();
            for (int h = 0; h < HV; ++h) for (int c = 0; c < 128; ++c) for (int r = 0; r < 128; ++r) want[(size_t) r * 4096 + (size_t) h * 128 + c] = in[(size_t) h * 16384 + (size_t) c * 128 + r];
            float *d_in = dalloc_zero<float>(GDN_S_FLOATS), *d_out = dalloc_zero<float>(GDN_S_FLOATS);
            CK(cudaMemcpy(d_in, in.data(), in.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaDeviceSynchronize());   // from pageable memory the copy may return before its last bytes are on the card, and st does not wait for the default stream
            k_gdn_transpose(d_in, d_out, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(got.data(), want.data(), got.size() * 4) != 0) ++bad;
            // 1b. the way back (S2b write-back): untranspose(transpose(x)) == x, bit for bit
            float* d_back = dalloc_zero<float>(GDN_S_FLOATS);
            k_gdn_untranspose(d_out, d_back, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(got.data(), d_back, got.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(got.data(), in.data(), got.size() * 4) != 0) ++bad;
            cudaFree(d_back);
            cudaFree(d_in); cudaFree(d_out);
        }
        const int bad1 = bad;
        // 2. K/V f16 -> int8-64 (identity page table, 37 cells), the rule of kv_append_q8
        const int nc = 37;
        {
            std::vector<__half> k((size_t) nc * 512), v((size_t) nc * 512);
            for (size_t i = 0; i < k.size(); ++i) { k[i] = __float2half(rnd() * (1.0f + 3.0f * (float) ((i / 64) % 5))); v[i] = __float2half(rnd() * 0.3f); }
            const size_t rows_w = (size_t) ((nc + 3) / 4) * NKV * 4;   // pages x kv heads x page size
            std::vector<int8_t> kq_w(rows_w * 256), vq_w(rows_w * 256);
            std::vector<uint16_t> ks_w(rows_w * 4), vs_w(rows_w * 4);
            for (int pass = 0; pass < 2; ++pass) {
                const std::vector<__half>& src = pass ? v : k;
                std::vector<int8_t>& qw = pass ? vq_w : kq_w;
                std::vector<uint16_t>& sw = pass ? vs_w : ks_w;
                for (int p = 0; p < nc; ++p) for (int h = 0; h < NKV; ++h) for (int g = 0; g < 4; ++g) {
                    float amax = 0;
                    for (int t = 0; t < 64; ++t) amax = std::max(amax, std::fabs(__half2float(src[(size_t) p * 512 + h * 256 + g * 64 + t])));
                    const __half hs = __float2half_rn(amax / 127.0f);
                    const float sf = __half2float(hs);
                    const size_t row = ((size_t) (p / 4) * NKV + h) * 4 + (p % 4);   // identity page table
                    for (int t = 0; t < 64; ++t) {
                        int qv = 0;
                        if (sf > 0.0f) { qv = (int) std::nearbyint(__half2float(src[(size_t) p * 512 + h * 256 + g * 64 + t]) / sf); qv = std::max(-127, std::min(127, qv)); }
                        qw[row * 256 + g * 64 + t] = (int8_t) qv;
                    }
                    sw[row * 4 + g] = __half_as_ushort(hs);
                }
            }
            const size_t rows = (size_t) ((nc + 3) / 4) * NKV * 4;
            void *d_k, *d_v;
            CK(cudaMalloc(&d_k, k.size() * 2)); CK(cudaMalloc(&d_v, v.size() * 2));
            CK(cudaMemcpy(d_k, k.data(), k.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_v, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
            int8_t *kq = dalloc_zero<int8_t>(rows * 256), *vq = dalloc_zero<int8_t>(rows * 256);
            uint16_t *ks = dalloc_zero<uint16_t>(rows * 4), *vs = dalloc_zero<uint16_t>(rows * 4);
            std::vector<int32_t> pt(16);
            for (int i = 0; i < 16; ++i) pt[i] = i;
            int32_t* d_pt = dalloc_zero<int32_t>(16);
            CK(cudaMemcpy(d_pt, pt.data(), 64, cudaMemcpyHostToDevice));
            CK(cudaDeviceSynchronize());
            k_kv_to_q8(d_k, d_v, nc, kq, vq, ks, vs, d_pt, st);
            CK(cudaStreamSynchronize(st));
            std::vector<int8_t> kq_g(rows * 256), vq_g(rows * 256);
            std::vector<uint16_t> ks_g(rows * 4), vs_g(rows * 4);
            CK(cudaMemcpy(kq_g.data(), kq, kq_g.size(), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(vq_g.data(), vq, vq_g.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(ks_g.data(), ks, ks_g.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(vs_g.data(), vs, vs_g.size() * 2, cudaMemcpyDeviceToHost));
            // compare only the rows the 37 cells fill (the page tail past the last cell is zero on both sides)
            for (int p = 0; p < nc; ++p) for (int h = 0; h < NKV; ++h) {
                const size_t row = ((size_t) (p / 4) * NKV + h) * 4 + (p % 4);
                if (std::memcmp(&kq_g[row * 256], &kq_w[row * 256], 256) != 0) ++bad;
                if (std::memcmp(&vq_g[row * 256], &vq_w[row * 256], 256) != 0) ++bad;
                if (std::memcmp(&ks_g[row * 4], &ks_w[row * 4], 8) != 0) ++bad;
                if (std::memcmp(&vs_g[row * 4], &vs_w[row * 4], 8) != 0) ++bad;
            }
            cudaFree(d_k); cudaFree(d_v); cudaFree(kq); cudaFree(vq); cudaFree(ks); cudaFree(vs); cudaFree(d_pt);
        }
        const int bad2 = bad - bad1;
        // 3. indexer raw keys: row [raw 128 | pooled 128] f16 -> f32 [cell][128]
        {
            const int n = 53;
            std::vector<__half> in((size_t) n * 256);
            for (__half& h : in) h = __float2half(rnd() * 2.0f);
            std::vector<float> want((size_t) n * 128), got((size_t) n * 128);
            for (int c = 0; c < n; ++c) for (int e = 0; e < 128; ++e) want[(size_t) c * 128 + e] = __half2float(in[(size_t) c * 256 + e]);
            void* d_in;
            CK(cudaMalloc(&d_in, in.size() * 2));
            CK(cudaMemcpy(d_in, in.data(), in.size() * 2, cudaMemcpyHostToDevice));
            float* d_out = dalloc_zero<float>(want.size());   // (waits for the copy above too)
            k_idx_raw(d_in, 256, d_out, n, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(got.data(), want.data(), got.size() * 4) != 0) ++bad;
            cudaFree(d_in); cudaFree(d_out);
        }
        CK(cudaGetLastError());
        cudaStreamDestroy(st);
        if (bad) say("handover kernels: FAILED (GDN transposition and back: %d, K/V f16->int8-64: %d rows, indexer raw keys: %d)", bad1, bad2, bad - bad1 - bad2);
        else say("handover kernels (GDN transposition and back, K/V f16->int8-64, indexer raw keys): %s", "bit-exact against the host references");
        return bad ? FLE_BASALT_E_SELFTEST : FLE_BASALT_OK;
    } catch (const std::exception& e) {
        say("check_handover: %s", e.what());
        return FLE_BASALT_E_CUDA;
    }
}

// Marble MoE (FLE_BASALT_MOE_CACHE=1): the device mirror of FLE's MoE cache and the fills Basalt hands back (fle_basalt.h, fle_basalt_moecache_ctl)
namespace fle_basalt {
void stage_mirror(Weights& W, void* stream) {
    MoeStage& S = W.stage;
    if (!S.on || S.ctl == nullptr) return;
    fle_basalt_moecache_ctl* c = S.ctl;
    if (c->gen == c->gen_seen) return;
    const int32_t* res_src = (const int32_t*) (c + 1);
    const int32_t* own_src = res_src + (size_t) kLayers * kExperts;
    cudaStream_t cs = (cudaStream_t) stream;
    if (cs != nullptr) {
        CK(cudaMemcpyAsync(S.res_all, res_src, (size_t) kLayers * kExperts * 4, cudaMemcpyHostToDevice, cs));
        CK(cudaMemcpyAsync(S.own, own_src, (size_t) S.n_slot_words * 4, cudaMemcpyHostToDevice, cs));
        CK(cudaMemsetAsync(S.ref, 0, (size_t) S.n_slot_words, cs));
    } else {
        CK(cudaMemcpy(S.res_all, res_src, (size_t) kLayers * kExperts * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(S.own, own_src, (size_t) S.n_slot_words * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(S.ref, 0, (size_t) S.n_slot_words));
    }
    c->gen_seen = c->gen;
}

uint32_t stage_report(Weights& W) {
    MoeStage& S = W.stage;
    if (!S.on || S.ctl == nullptr) return 0;
    uint32_t h[4] = {0, 0, 0, 0};
    CK(cudaMemcpy(h, S.dlog_n, 16, cudaMemcpyDeviceToHost));
    if (h[0] == 0 && h[1] == 0 && h[2] == 0) return 0;
    fle_basalt_moecache_ctl* c = S.ctl;
    int32_t* log = (int32_t*) (c + 1) + (size_t) kLayers * kExperts + (size_t) S.n_slot_words;
    const uint32_t n = std::min(h[0], S.log_cap);
    const uint32_t have = c->log_n;
    if (h[1] != 0 || have + n > S.log_cap) {
        c->log_over = 1;   // FLE cannot learn every fill: it stops using Basalt with the cache (see fle-basalt-shadow.cpp)
    } else if (n > 0) {
        CK(cudaMemcpy(log + 2 * (size_t) have, S.dlog, (size_t) n * 8, cudaMemcpyDeviceToHost));
        c->log_n = have + n;
    }
    c->stage_err += h[2];
    c->n_stage_total += h[0];
    CK(cudaMemset(S.dlog_n, 0, 16));
    return h[2];
}
}  // namespace fle_basalt
