// fle_prompt.cu - FLE code (MIT like the rest of FLE): prefill in FLE, stage 1b (Max 21.12.2026 "Prefill in FLE", Nr. 2414).
//
// The layer chain of a prompt ubatch over all its T rows at once, on the decode arena of fle_shadow.cu (GDN state, conv history, PLE history,
// indexer state) and FLE's q8_0 cells (K/V and indexer rows, cell = position).  Called by fle_basalt_prompt_run (fle_shadow.cu), which owns the
// arena, the head and the hand-over of the h rows.
//
// The chain follows Basalt v0.10.0's prompt path (src/models/qwen4exp/prefill/layer.cpp, gdn.cpp, qsa.cpp, routing.cpp, expert_mmq.cpp,
// shared_expert.cpp, combine.cpp, ple.cpp @ cad2bacd, MIT, Copyright (c) 2026 Jesús Gulfo; originated in Strata, MIT), re-written for FLE's
// weights (fle_weights.h) and caches:
//   hc        BF16 residual rows R [T][4][2048]; hc_read (norm, inject logits, BF16 image) -> hc down (hc8 copy dequantized, cuBLAS BF16) ->
//             gr_silu -> gr_up_mix (hc up, mix); the half's write fused with the next half's read (hc_read with bo)
//   dense     every dense projection Q8_0 on the int8 tensor cores (Gemm::q8_multi over the FP16 rows), router / shexp gate / beta-alpha /
//             indexer projections BF16 (cuBLAS or Basalt's thin kernel)
//   GDN       gdn_gates + gdn_recurrence_bf16 (16-token chunks on tensor cores, src/kernels/cuda/gdn_prompt.cu, Apache-2.0, Nr. 1977) on the arena
//             state, the closing norm as BF16 rows -> FP16 -> ssm_out
//   QSA       the decode kernels batched over T rows (they take any row count): qsa_dec_kv_post (K normed, roped, rotated like FLE's cells,
//             q8_0 straight into FLE's cells), native_qsa_indexer_append_batch (indexer state), the indexer rows into FLE's cells (q8_0),
//             qsa_dec_q_post, the block scores and the top-k in row windows (FLE_BASALT_PROMPT_SEL), qsa_dec_attn over FLE's q8_0 rows (mode 7) in row batches,
//             the gated rows -> FP16 -> attn_output
//   MoE       router + shexp gate in one launch, route (top-8, renormalised), shared expert (Q8_0 gate/up -> SwiGLU FP16 -> down), the routed
//             experts through llama.cpp's MMQ (moe_mmq.cu) IN PLACE in FLE's stacked expert tensors (a pointer table per product; the
//             grouping of the (token, k) pairs by expert on the host, one stream sync per layer as in Basalt), moe_combine
//   PLE       layer 1: R widened to FP32, key / value as BF16 GEMMs, native_ple_postops_batch (the per-token arithmetic, history advanced)
// Rows of a ubatch larger than the chunk (FLE_BASALT_PROMPT_CHUNK, default the caller's largest ubatch) run as consecutive chunks.
//
// FLE 2.2, smaller rows, so that chunks of 16,384 rows fit (chain memory of a 16,448-row chunk: about 3.2 GiB before, 2.2 GiB with the lossless ones, 1.9 GiB with FLE_BASALT_PROMPT_QKV16 too; computed):
//   FLE_BASALT_PROMPT_SCHMAL  1 (default): the FP32 mixed rows only when an expert path reads them, xn16 (needed by the head over all rows and the draft rows only) inside the
//                             shared region, the draft's h rows gathered and normed in one launch; 0: as before.  The same bits.
//   FLE_BASALT_PROMPT_GATE    1: the queries as FP16 rows, V's rotation and the gate in the attention kernel's epilogue; 2 (default): and, with int8 rows
//                             (FLE_BASALT_DENSE_I8), the output projection's int8 input too; 0: FP32 rows, a second and a third kernel.  The same bits.
//   FLE_BASALT_PROMPT_QKV16   0 (default); 1: q | k | v leave their product as BF16 rows (one more rounding; Basalt's prompt path does this)
//   FLE_BASALT_PROMPT_IDX8    0 (default); 1: the indexer's two projections as int8 rows on the int8 tensor cores (near-ties can select another block)
//   FLE_BASALT_PROMPT_R16     1 (default): the residual rows R only as BF16, widened where FP32 rows are read (the PLE block's batches, the h rows, the last row for the head);
//                             0: an FP32 allocation of every row whose first half holds them.  The same bits.  (FLE_BASALT_PROMPT_CHECK > 0 keeps the FP32 rows, it reads them.)
// and two that change no memory:
//   FLE_BASALT_PROMPT_SWIGLU8 1 (default): with int8 rows (FLE_BASALT_DENSE_I8) the shared expert's SwiGLU writes the down product's int8 input itself; 0: FP16 rows and a
//                             second kernel.  The same bits.
//   FLE_BASALT_PROMPT_PLE_ROWS  512 (default): PLE batches of at most that many rows, so that a batch's rows (about 110 KiB each) stay in the L2; 0: as many as the region
//                             takes.  Recorded 25.12.2026: 0.76 ms per 1,000 rows in chunks of 692 rows, 0.88 in one batch of 8,192.  The same bits: the history advances
//                             batch by batch, and gemm.cu runs one cuBLAS algorithm per weight shape whatever the row count (#132)
// The hyper-connections with E4M3 rows (after Basalt pull request #4022):
//   FLE_BASALT_PROMPT_HC_SLICE  unset (default): the write of a half with the next half's read, its down product and its up mix run slice by slice, so that R's rows and the
//                             scratch rows between the kernels stay in the L2; rows of a slice from the L2 size and the SM count (1,280 on 64 MiB and 82 SMs);
//                             n: slices of n rows (rounded up to a multiple of 128); 0: each kernel over the whole chunk.  The same bits.
//   FLE_BASALT_PROMPT_HC_WALK   7 (default), a sum of 1: the read, 2: the up mix with blocks that walk over many tokens (weights and stages stay in the block instead of a
//                             block a token or tile), 4: the two writes of a chunk that no read follows eight values a thread, behind the experts' sum in one kernel;
//                             0: Basalt's kernels.  The same bits.
#include "fle_weights.h"
#include "fle_dense_i8.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/native_mmvq.hpp"   // kNativeI8Row
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include "basalt/prefill/moe_fp4_kq.hpp"   // (moe_fp4.hpp and the K-quant entry points)
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include "fle_prompt.h"

namespace fle_basalt_pattn {   // stage 3: fle_prompt_attn.cu (Apache-2.0 section, Nr. 1977)
size_t union_scratch_bytes(int64_t n_q);
void union_attn(const void* q, const void* k_cells, const void* v_cells, long long row_bytes, bool vrot, const int32_t* ids, const int32_t* steps, int64_t cap,
                int64_t n_q, int n_kv_heads, const void* q_full, bool gate_bf16, float* attn, uint16_t* out16, void* scratch, cudaStream_t st,
                int8_t* codes = nullptr, float* scales = nullptr);
}  // namespace fle_basalt_pattn

namespace fle_basalt_prows {   // fle_prompt_rows.cu
void q_rows_f16(const void* q_full, bool bf16, const float* q_norm, uint16_t* q16, int64_t pos0, int64_t T, int n_head, bool rot, float eps,
                const basalt::kernels::RopeScaling& scaling, cudaStream_t st);
void kv_rows_bf16(const uint16_t* K, const uint16_t* V, const float* k_norm, void* k_cells, void* v_cells, int64_t row_bytes, int64_t pos0, int64_t T, int64_t n_skip,
                  int n_kv, int rot, float eps, const basalt::kernels::RopeScaling& scaling, cudaStream_t st);
void mtp_h_rows(const float* const* rows, const float* gamma, uint16_t* hn16, int64_t T, float eps, cudaStream_t st);
bool mtp_hnorm_ganz();   // FLE_MTP_HNORM_VOLL
}  // namespace fle_basalt_prows

namespace fle_basalt_q8 {
void idx_cells_write_q8(const float* raw, const float* pooled_base, void* dst_base, long long row_bytes, long long pos0, int t0, int T, cudaStream_t s);
}  // namespace fle_basalt_q8

namespace K = basalt::kernels;
namespace PF = basalt::prefill;

namespace fle_basalt {
namespace {

constexpr int N = 2048, HC = 4, D = N * HC, LR = 256, NE = 256, KT = 8, NL = 40, FF = 512, SFF = 512;
constexpr int NH = 16, NKV = 2, HD = 256, IQ = 4, ID = 128, HV = 32, C = 8192, ZV = 4096;
constexpr float EPS = 1e-6f;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CK(x) ck((x), #x)

// a default-on switch: off only with the value 0
bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || std::strcmp(v, "0") != 0;
}
double host_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// BF16 rows of an hc8 copy (the inject rows hc_read takes as BF16 [4][8192])
const uint16_t* hc8_bf16_rows(const HcMat& m, int rows, int cols, std::vector<void*>& owned) {
    K::Hc8View v;
    if (!K::hc8_view(m.key, v) || v.rows != rows || v.cols != cols) throw std::runtime_error("prompt: an hc inject copy is not an hc8 copy of [4][8192]");
    uint16_t* p = nullptr;
    CK(cudaMalloc((void**) &p, (size_t) rows * cols * 2 + 256));
    owned.push_back(p);
    K::hc8_dequant_bf16(v, 0, rows, p, nullptr);
    return p;
}

// an hc8 copy as BF16 rows with ITS group size (FLE's up copies: one f16 scale per 16 values, L-097; hc8_dequant_bf16 assumes 32): q * scale rounded once
__global__ void hc8g_bf16_kernel(const int8_t* __restrict__ q, const uint16_t* __restrict__ s, int cols, int srow, int g, int64_t n, uint16_t* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / cols;
    const int k = (int) (i % cols);
    const float sc = __half2float(__ushort_as_half(s[r * srow + k / g]));
    out[i] = __bfloat16_as_ushort(__float2bfloat16_rn((float) q[i] * sc));
}

// MTP prompt rows: the target's h rows (device pointers, one a row) into stream-major rows hs [4][T][2048]
__global__ void gather_h_streams_kernel(const float* const* __restrict__ rows, float* __restrict__ hs, int T) {
    const int t = blockIdx.y;
    const float* src = rows[t];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < D; i += gridDim.x * blockDim.x) hs[((size_t) (i / N) * T + t) * N + (i % N)] = src[i];
}
// R[t][st][d] = yh[st][t][d] + ye[t][d] (the decode path's add_streams_broadcast over stream-major yh)
__global__ void mtp_r_kernel(const float* __restrict__ yh, const float* __restrict__ ye, float* __restrict__ R, int T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * D) return;
    const int64_t t = i / D, st = (i % D) / N, d = i % N;
    R[i] = yh[(st * T + t) * N + d] + ye[t * N + d];
}

// FP8 hyper-connection copies (Basalt's hc_fp8 section, NInfer's row-scaled rounding, tools/convert/checkpoint_tensors.py fp8_row_quantize): per row the BF16 scale
// RNE(amax / 448) (the smallest subnormal when that underflows), each value times the scale's FP32 reciprocal, rounded to the nearest E4M3 code (saturated, ties to
// even); an all-zero row is zero codes and a zero scale.  Source F16 (bf = 0) or BF16 (bf = 1) rows of `cols` values.  One block of 256 a row.
__global__ void __launch_bounds__(256) fp8_rows_kernel(const uint16_t* __restrict__ src, int cols, int bf, uint8_t* __restrict__ codes, uint16_t* __restrict__ scales) {
    __shared__ float wm[8];
    const int r = blockIdx.x, t = threadIdx.x;
    const uint16_t* row = src + (size_t) r * cols;
    auto val = [&](int i) { return bf ? __uint_as_float((uint32_t) row[i] << 16) : __half2float(__ushort_as_half(row[i])); };
    float m = 0.0f;
    for (int i = t; i < cols; i += 256) m = fmaxf(m, fabsf(val(i)));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((t & 31) == 0) wm[t >> 5] = m;
    __syncthreads();
    m = 0.0f;
    for (int i = 0; i < 8; ++i) m = fmaxf(m, wm[i]);
    uint16_t sw = __bfloat16_as_ushort(__float2bfloat16_rn(m / 448.0f));
    if (m > 0.0f && (sw & 0x7fffu) == 0) sw = 1;   // the smallest subnormal
    const float sc = __uint_as_float((uint32_t) sw << 16);
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    for (int i = t; i < cols; i += 256) codes[(size_t) r * cols + i] = (uint8_t) __nv_cvt_float_to_fp8(val(i) * inv, __NV_SATFINITE, __NV_E4M3);
    if (t == 0) scales[r] = sw;
}

__global__ void scatter_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ idx, char* __restrict__ dst, long long ld, int n) {   // (scatter_rows16_kernel: BF16 rows)
    const int r = blockIdx.y;
    if (r >= n) return;
    const float4* s = (const float4*) (src + (size_t) r * D);
    float4* d = (float4*) (dst + (long long) (idx ? idx[r] : r) * ld);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < D / 4; i += gridDim.x * blockDim.x) d[i] = s[i];
}

// FLE_BASALT_PROMPT_R16: BF16 rows read as FP32 rows, eight values (16 bytes) a thread
__device__ __forceinline__ void widen8(const uint16_t* src, float* dst) {
    const uint4 u = *reinterpret_cast<const uint4*>(src);
    float4* d = reinterpret_cast<float4*>(dst);
    d[0] = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
    d[1] = make_float4(__uint_as_float(u.z << 16), __uint_as_float(u.z & 0xffff0000u), __uint_as_float(u.w << 16), __uint_as_float(u.w & 0xffff0000u));
}
__global__ void widen_rows_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n8) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (int64_t) gridDim.x * blockDim.x) widen8(src + 8 * i, dst + 8 * i);
}
void widen_rows(const uint16_t* src, float* dst, int64_t rows, cudaStream_t cs) {   // rows of D values
    const int64_t n8 = rows * D / 8;
    widen_rows_kernel<<<(unsigned) std::min<int64_t>((n8 + 255) / 256, 4096), 256, 0, cs>>>(src, dst, n8);
    CK(cudaGetLastError());
}
void widen_emb(const uint16_t* src, float* dst, int64_t rows, cudaStream_t cs) {   // rows of N values
    const int64_t n8 = rows * N / 8;
    widen_rows_kernel<<<(unsigned) std::min<int64_t>((n8 + 255) / 256, 4096), 256, 0, cs>>>(src, dst, n8);
    CK(cudaGetLastError());
}
__global__ void scatter_rows16_kernel(const uint16_t* __restrict__ src, const int32_t* __restrict__ idx, char* __restrict__ dst, long long ld, int n) {
    const int r = blockIdx.y;
    if (r >= n) return;
    const uint16_t* s = src + (size_t) r * D;
    float* d = (float*) (dst + (long long) (idx ? idx[r] : r) * ld);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < D / 8; i += gridDim.x * blockDim.x) widen8(s + 8 * i, d + 8 * i);
}
// gr_broadcast for rows that arrive as BF16: row t into the four streams of R, 16 bytes a thread
__global__ void broadcast16_kernel(const uint16_t* __restrict__ e, uint16_t* __restrict__ R, int64_t T) {
    const int64_t n8 = T * (D / 8);
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (int64_t) gridDim.x * blockDim.x)
        *reinterpret_cast<uint4*>(R + 8 * i) = *reinterpret_cast<const uint4*>(e + i / (D / 8) * N + i % (N / 8) * 8);
}
void broadcast16(const uint16_t* e, uint16_t* R, int64_t T, cudaStream_t cs) {
    broadcast16_kernel<<<(unsigned) std::min<int64_t>((T * (D / 8) + 255) / 256, 4096), 256, 0, cs>>>(e, R, T);
    CK(cudaGetLastError());
}
// mtp_r_kernel's rows, rounded to BF16 (r_narrow's rounding)
__global__ void mtp_r16_kernel(const float* __restrict__ yh, const float* __restrict__ ye, uint16_t* __restrict__ R, int T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * D) return;
    const int64_t t = i / D, st = (i % D) / N, d = i % N;
    uint32_t u = __float_as_uint(yh[(st * T + t) * N + d] + ye[t * N + d]);
    u += 0x7fffu + ((u >> 16) & 1u);
    R[i] = (uint16_t) (u >> 16);
}

}  // namespace

struct Prompt {
    const Weights* W = nullptr;
    PF::HcCombine comb{};   // FLE_BASALT_PROMPT_D16: the routed experts' BF16 rows, summed by the next hc read (cleared there)
    int gpu = 0, Tmax = 0;
    bool native = false;                    // dense weights outside Q8_0: the dequant scratch is bound
    cudaStream_t cs = nullptr;
    PF::Gemm gemm;
    std::unique_ptr<PF::mmq::Context> mmq;
    std::vector<void*> owned;
    // per layer: the inject rows of both halves (BF16 [4][8192]); [il][0] attention half, [il][1] FFN half
    const uint16_t* inj16[NL][2] = {};
    const uint16_t* inj16_mtp = nullptr;   // the MTP draft layer's attention half (made at its first prompt rows)
    const float** d_hptr = nullptr;        // MTP prompt rows: the h rows' device pointers [Tmax]
    const float** h_hptr = nullptr;        // pinned
    // persistent rows
    float* Rf = nullptr;                    // [Tmax][D] FP32 allocation; R's BF16 rows live in its first half (Rb).  nullptr (FLE_BASALT_PROMPT_R16): Rb is all there is
    float* r_last = nullptr;                // [D] FP32: the last row, when Rf is nullptr
    uint16_t* Rb = nullptr;
    float *emb = nullptr, *ple_emb = nullptr, *inj = nullptr, *grs = nullptr, *lo = nullptr, *gated = nullptr, *mixed = nullptr;
    uint16_t *xn16 = nullptr, *lo16 = nullptr, *mixed_bf = nullptr, *mixed_h = nullptr, *bo = nullptr;
    int32_t *steps = nullptr, *posb = nullptr, *d_skip = nullptr;
    void* plane = nullptr;
    size_t plane_bytes = 0;
    uint8_t* region = nullptr;
    size_t region_bytes = 0;
    int64_t ple_rows = 0;                   // rows of one PLE batch (as many as the region takes)
    bool fused[NL] = {};                    // the layer's experts take the fused kernels (decided once: the region is sized for it)
    bool fp4[NL] = {};                      // ... NVFP4 experts on the FP4 tensor cores (fle_prompt_fp4.cuh; fused is set too: moe_fused hands over)
    // host staging: pinned, one block (h_steps is its start), written again only after up_ev (the copies of the previous rows are done)
    int32_t *h_steps = nullptr, *h_pos = nullptr, *h_skip = nullptr;
    cudaEvent_t up_ev = nullptr;
    // FLE_BASALT_PROMPT_ASYNC (default 1): page-locked caller rows go up without a host wait, the PLE rows on a side stream beside layer 0 (ple_up: the copy is done,
    // ple_done: the chain has read the previous chunk's rows)
    bool async = false, rows_async = false;
    cudaStream_t up_cs = nullptr;
    cudaEvent_t ple_up = nullptr, ple_done = nullptr;
    // the embedding rows on the device: emb holds the emb_n rows of the host address emb_src (id emb_id, 0: nobody may reuse them); the next call's lie in ple_emb once the chain has
    // read the PLE rows (next_*; next_up: that copy is done)
    size_t emb_cap = 0;                     // bytes of emb and of ple_emb each
    bool emb_b16 = false, next_b16 = false;
    uint64_t emb_id = 0, next_id = 0;
    const char *emb_src = nullptr, *next_src = nullptr;
    int64_t emb_n = 0, next_n = 0;
    cudaEvent_t next_up = nullptr;
    bool next_open = false;                 // the copy of the next rows may still read the caller's memory
    uint64_t n_next = 0, n_next_hit = 0, n_mtp_hit = 0, n_mtp_emb = 0;
    // states inside the chunk (PromptOut::n_save): each layer's rows go through one of kSaves device buffers (state row, conv row; the PLE history in the same place) and over the
    // side stream sv_cs into the caller's page-locked memory.  sv_full: the chain has filled the buffer, sv_free: the copy has read it
    static constexpr int kSaves = 4;
    const PromptOut* sv = nullptr;          // the running call's (nullptr: nothing to save)
    int64_t sv_off = 0;                     // rows of the call before the current chunk
    int sv_asked = 0;                       // states whose memory the caller has released (save_ready)
    float* sv_buf = nullptr;                // [kSaves][kSaveFloats]
    cudaStream_t sv_cs = nullptr;
    cudaEvent_t sv_full[kSaves] = {}, sv_free[kSaves] = {};
    int sv_at = 0;
    uint64_t n_saved = 0;
    int32_t* h_ids = nullptr;               // pinned [Tmax * KT]
    uint8_t* h_pack = nullptr;              // pinned: slot, src, bounds, pointer tables
    uint8_t* d_pack = nullptr;
    size_t pack_bytes = 0;
    int32_t* ident = nullptr;               // identity row map [Tmax * KT]
    int32_t* d_hidx = nullptr;              // the h rows' destinations
    int32_t* h_hidx = nullptr;              // pinned
    uint16_t* up16 = nullptr;               // [D][LR]: the half's hc up rows as BF16 (hc8g_bf16_kernel)
    bool gate_in = false;                   // FLE_BASALT_PROMPT_GATE (and the union attention runs): FP16 queries, the gate inside the attention kernel
    bool qkv16 = false;                     // FLE_BASALT_PROMPT_QKV16: BF16 rows of q | k | v
    const void *iq8[NL] = {}, *ik8[NL] = {};   // FLE_BASALT_PROMPT_IDX8: the indexer's projections as int8 rows [512][2048], [128][2048] (codes, then scales)
    // FP8 hyper-connections (opt-in FLE_BASALT_PROMPT_HC8=1; default the BF16 path): E4M3 rows with BF16 row scales of each half's down [256][8192] and up [8192][256]
    struct Hc8f {
        uint8_t *dq = nullptr, *uq = nullptr;
        uint16_t *ds = nullptr, *us = nullptr;
    };
    Hc8f hcf[NL][2];
    bool fp8 = false;
    uint8_t *xq8 = nullptr, *lq8 = nullptr;   // the normed rows' E4M3 image [T][D], the SiLU rows' [T][LR]
    float *xs = nullptr, *ls = nullptr;       // their row scales [T]
    int64_t hc_rows = 0;                      // FLE_BASALT_PROMPT_HC_SLICE: rows of a hyper-connection slice, then xq8, lq8, xs, ls hold one slice; 0: no slices
    bool hc_ready = false;                    // hc_slices has made the next half's mixed rows behind the previous half's write
    int64_t attn_stride = 0;                // scratch floats a query of qsa_dec_attn
    // FLE_BASALT_PROMPT_SEL_PRUEF=1 (check only): the ids of the selection as it was before FLE_BASALT_PROMPT_SEL, and what differed
    int32_t* sel_ref = nullptr;
    uint64_t sel_rows = 0, sel_bad_rows = 0, sel_cells = 0, sel_bad_cells = 0;
    // Experts in host memory: the layers that keep them there (x_il), a ring of two layers' experts on the card and a copy stream.  While the chain computes one
    // layer the next one crosses the bus; after the last layer the first ones follow, so the next chunk (or prompt) finds them on the card.
    struct XSlot {
        uint8_t* p = nullptr;
        uint8_t* t[3] = {};                // FLE_BASALT_PROMPT_LEIHE: gate, up and down lie apart, each in its bank of FLE's MoE cache (p = t[0]); nullptr: one block, x_teil
        int ord = -1;                      // which entry of x_il it holds (or receives)
        bool have[NE] = {};                // the experts of that layer it holds (or receives)
        bool bank[NE] = {};                // those the gather kernel (also) wrote from FLE's MoE cache
        bool used = false;                 // `done` has been recorded
        cudaEvent_t ready = nullptr, done = nullptr;
    };
    XSlot xs_[2];
    // FLE_BASALT_PROMPT_LEIHE bit 1: the ring's slots are n slots (from s0) of one group of FLE's MoE cache.  From the first chunk of a prompt (leihe_nehmen) until
    // prompt_banks_return their experts (own) count as missing; then they come back from host memory.  FLE's slot maps and the device's never change: nobody else notices.
    struct Leihe {
        bool on = false, weg = false, pruef = false;
        const Experts* G = nullptr;
        int s0 = 0, n = 0;
        std::vector<int32_t> own;          // key il * NE + e of each lent slot, -1: empty
        uint64_t n_mal = 0, bytes = 0, geprueft = 0, falsch = 0;
        double ms = 0;
    } lh;
    int32_t* x_res_dev = nullptr;          // device: x_res of the chunk (the lent slots' experts missing) for the gather kernel; nullptr: the stage's own table
    std::vector<int32_t> x_res_up[2];      // ... its host copies, used in turn: one is written again only after its upload is done (x_res_ev)
    cudaEvent_t x_res_ev[2] = {};
    int x_res_at = 0;
    bool x_letzt = false;                  // no chunk follows this one: the ring does not fetch ahead for it
    bool x_direkt = false;                 // bit 2: MMQ layers read the experts the cache holds in their bank slots
    const Experts* x_bank = nullptr;       // ... the layer's banks while moe_half_on_card runs, and its row of x_res
    const int32_t* x_bank_res = nullptr;
    std::vector<int> x_il;
    int x_next = 0;                         // the entry of x_il fetched next
    cudaStream_t x_cs = nullptr;
    uint64_t x_bytes = 0, x_miss = 0;
    // FLE_BASALT_PROMPT_BANKS (default 1): an expert FLE's MoE cache holds on the card is copied from its bank into the ring slot instead of crossing the bus.
    // x_res is the slot map (layer * NE + expert, -1 = host only) at the start of the chunk; nothing changes the banks while a prompt_run is under way.
    bool x_banks = false;
    std::vector<int32_t> x_res;
    uint64_t x_bank_bytes = 0;
    bool x_check = false;                  // FLE_BASALT_PROMPT_BANKS=2: every ring slot is compared with the host experts before its use
    uint64_t x_checked = 0, x_bad = 0, x_checked_banks = 0;
    bool x_order = false;                  // FLE_BASALT_PROMPT_BANKS=3: checksums of the slot on the chain's stream before and after its use (x_sum)
    size_t x_slot_bytes = 0;
    unsigned long long* x_sums = nullptr;  // device [x_il.size()][2][3][NE]
    std::vector<std::vector<unsigned long long>> x_ref;   // the host experts' sums, made at a layer's first comparison
    // FLE_BASALT_PROMPT_RING (default 1): a slot keeps its layer when the ring would load the same one again (one or two host layers; one: a single slot), and gathered
    // experts count as present; 0: as before.  FLE_BASALT_PROMPT_XBATCH (default 1): a layer's host copies in one cudaMemcpyBatchAsync; 0: one call each
    bool x_ring = false, x_batch = false;
    std::vector<void*> x_dst, x_src;       // the host copies collected for one layer
    std::vector<size_t> x_len;
    uint64_t x_copies = 0, x_calls = 0, x_fills = 0;
    double x_ms = 0;                       // host time in x_fill
    int (*ple_ready)(void*) = nullptr;     // the caller's wait for its PLE rows (cleared after the first call of a prompt_run)
    void* ple_user = nullptr;
    uint64_t n_run = 0, n_rows = 0;
    double ms_host_group = 0;
    // FLE_BASALT_PROMPT_PROF=1: CUDA events between the chain's sections, summed per section name (printed every 64 ubatches and by prompt_stats)
    bool prof = false;
    std::vector<cudaEvent_t> pev;
    std::vector<const char*> pname;
    int pn = 0;
    std::vector<std::pair<std::string, double>> psum;
    double prof_rows = 0;

    ~Prompt() {
        cudaSetDevice(gpu);
        if (x_cs) cudaStreamSynchronize(x_cs);   // the prefetch behind the last chunk may still run
        for (void* p : owned) cudaFree(p);
        if (h_steps) cudaFreeHost(h_steps);
        for (cudaEvent_t e : {up_ev, ple_up, ple_done}) if (e) cudaEventDestroy(e);
        for (int i = 0; i < kSaves; ++i) for (cudaEvent_t e : {sv_full[i], sv_free[i]}) if (e) cudaEventDestroy(e);
        if (next_up) cudaEventDestroy(next_up);
        if (sv_cs) cudaStreamDestroy(sv_cs);
        if (up_cs) cudaStreamDestroy(up_cs);
        if (h_ids) cudaFreeHost(h_ids);
        if (h_pack) cudaFreeHost(h_pack);
        if (h_hidx) cudaFreeHost(h_hidx);
        if (h_hptr) cudaFreeHost(h_hptr);
        for (XSlot& x : xs_) { if (x.ready) cudaEventDestroy(x.ready); if (x.done) cudaEventDestroy(x.done); }
        for (cudaEvent_t e : x_res_ev) if (e) cudaEventDestroy(e);
        if (x_cs) cudaStreamDestroy(x_cs);
    }
    template <class X> X* dal(size_t n) {
        X* p = nullptr;
        CK(cudaMalloc((void**) &p, n * sizeof(X) + 256));
        owned.push_back(p);
        return p;
    }
};

void prompt_free(Prompt* p) { delete p; }

namespace {
// a section starts here (its name), the previous one ends
void pmark(Prompt& P, const char* name) {
    if (!P.prof) return;
    if (P.pn >= (int) P.pev.size()) {
        cudaEvent_t e;
        CK(cudaEventCreate(&e));
        P.pev.push_back(e);
        P.pname.push_back(nullptr);
    }
    CK(cudaEventRecord(P.pev[(size_t) P.pn], P.cs));
    P.pname[(size_t) P.pn] = name;
    ++P.pn;
}
void pflush(Prompt& P, int64_t T) {
    if (!P.prof || P.pn < 2) { P.pn = 0; return; }
    CK(cudaEventSynchronize(P.pev[(size_t) P.pn - 1]));
    for (int i = 0; i + 1 < P.pn; ++i) {
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, P.pev[(size_t) i], P.pev[(size_t) i + 1]));
        const std::string nm = P.pname[(size_t) i];
        auto it = std::find_if(P.psum.begin(), P.psum.end(), [&](const auto& x) { return x.first == nm; });
        if (it == P.psum.end()) P.psum.push_back({nm, (double) ms});
        else it->second += ms;
    }
    P.prof_rows += (double) T;
    P.pn = 0;
}
}  // namespace

namespace {

// region carving (the attention half, the MoE half and the PLE block run one after the other on the stream: they share it)
struct Carve {
    uint8_t* at;
    uint8_t* end;
    template <class X> X* take(size_t n) {
        X* p = (X*) at;
        at += (n * sizeof(X) + 255) & ~(size_t) 255;
        if (at > end) throw std::runtime_error("prompt: region too small");
        return p;
    }
};

size_t a256(size_t b) { return (b + 255) & ~(size_t) 255; }

size_t gdn_region(int64_t T) {
    return a256((size_t) T * C * 2) + a256((size_t) T * ZV * 2) + a256((size_t) T * 2 * HV * 4) + 2 * a256((size_t) T * HV * 4) + 2 * a256((size_t) T * ZV * 2) +
           a256(K::gdn_work_bytes(T, HV));
}
// slow: with the buffers of the decode attention (attn32; its scratch comes on top); gate_in: FP16 queries, no ungated rows; qkv16: BF16 rows of q | k | v
size_t qsa_region_fixed(int64_t T, int64_t cap, bool slow, bool gate_in, bool qkv16) {
    const size_t v = qkv16 ? 2 : 4;
    return a256(fle_basalt_pattn::union_scratch_bytes(T)) + a256((size_t) T * NH * 2 * HD * v) + 2 * a256((size_t) T * NKV * HD * v) + a256((size_t) T * NH * HD * (gate_in ? 2 : 4)) +
           a256((size_t) T * ID * 4) + a256((size_t) T * IQ * ID * 4) + a256((size_t) T * cap * 4) + ((slow ? 1 : 0) + (gate_in ? 0 : 1)) * a256((size_t) T * NH * HD * 4) +
           a256((size_t) T * NH * HD * 2);
}
constexpr size_t kScoreFloats = 8u << 20;   // the block scores of one row window (32 MiB)
// SwiGLU and H's q8_1 rows in one kernel; FLE_BASALT_PROMPT_SWQ=0: two kernels
bool mmq_swq() {
    static const bool on = std::getenv("FLE_BASALT_PROMPT_SWQ") == nullptr || std::strcmp(std::getenv("FLE_BASALT_PROMPT_SWQ"), "0") != 0;
    return on;
}
bool prompt_schmal();
// one kernel for SwiGLU and H: the FP32 rows of H do not exist, and the gate | up rows are read for the last time before the first down row is written: they share its memory
bool mmq_geteilt() { return prompt_schmal() && mmq_swq(); }
size_t moe_region(int64_t T) {
    const int64_t R = T * KT;
    if (mmq_geteilt())
        return a256((size_t) T * NE * 4) + 2 * a256((size_t) R * 4) + a256((size_t) T * 4) + 2 * a256((size_t) T * SFF * 2) + a256((size_t) T * N * 2) +
               a256(PF::mmq::q8_bytes(R, N)) + a256(PF::mmq::q8_bytes(R, FF)) + a256((size_t) R * std::max(N, 2 * FF) * 4);
    return a256((size_t) T * NE * 4) + 2 * a256((size_t) R * 4) + a256((size_t) T * 4) + 2 * a256((size_t) T * SFF * 2) + a256((size_t) T * N * 2) +
           a256(PF::mmq::q8_bytes(R, N)) + a256((size_t) R * 2 * FF * 4) + a256((size_t) R * FF * 4) + a256(PF::mmq::q8_bytes(R, FF)) + a256((size_t) R * N * 4);
}
// the fused experts with BF16 down rows (moe_half_on_card, then moe_fused with moe_d16)
size_t moe_fused_region(int64_t T) {
    const int64_t R = T * KT;
    return a256((size_t) T * NE * 4) + 2 * a256((size_t) R * 4) + a256((size_t) T * 4) + 2 * a256((size_t) T * SFF * 2) + a256((size_t) T * N * 2) +
           a256(PF::fused::act_bytes(T, N)) + a256(PF::fused::group_bytes(R, NE)) + 2 * a256((size_t) R * 4) + a256(PF::fused::act_bytes(R, FF)) + a256((size_t) R * N * 2);
}
size_t ple_region(int64_t T) { return 2 * a256((size_t) T * D * 4) + a256((size_t) T * N * 4) + a256((size_t) T * 4 * 4) + a256((size_t) T * N * 2); }
constexpr size_t kPleRowBytes = 2 * (size_t) D * 4 + (size_t) N * 4 + 16 + (size_t) N * 2;                          // ple_region without the roundings
// FLE_BASALT_PROMPT_SCHMAL (default 1, 0 = the buffers as before): see the head of this file
bool prompt_schmal() {
    static const bool on = env_on("FLE_BASALT_PROMPT_SCHMAL");
    return on;
}
constexpr size_t kMtpRowBytes = 3 * (size_t) D * 4 + (size_t) D * 2 + 2 * (size_t) N * 4 + (size_t) N * 2;         // the first carving of prompt_mtp_rows
constexpr size_t kMtpRowBytesSchmal = (size_t) D * 4 + (size_t) D * 2 + 2 * (size_t) N * 4 + (size_t) N * 2;       // ... with mtp_h_rows

// measurement only (FLE_BASALT_PROMPT_WEG, bit 0): the attention left out (wrong outputs; the ceiling of a faster attention in the real window)
bool attn_weg() {
    static const bool on = std::getenv("FLE_BASALT_PROMPT_WEG") != nullptr && (std::atoi(std::getenv("FLE_BASALT_PROMPT_WEG")) & 1) != 0;
    return on;
}
// stage 3 (default; FLE_BASALT_PROMPT_ATTN=0: the decode kernel in row batches): the query-tile block union over FLE's q8_0 cells, gated FP16 rows
bool attn_union() {
    static const bool on = env_on("FLE_BASALT_PROMPT_ATTN");
    return on;
}
// FLE_BASALT_PROMPT_COMBINE=1: the combine inside the down kernel (weighted atomic adds into an FP32 row per token) instead of the slot rows Dm
// and moe_combine (default off until measured)
// (the value is the width of the atomic adds: 1 float, 2 float2, 4 float4)
int moe_comb_vec() {
    static const int v = std::getenv("FLE_BASALT_PROMPT_COMBINE") != nullptr ? std::atoi(std::getenv("FLE_BASALT_PROMPT_COMBINE")) : 0;
    return v;
}
// FLE_BASALT_PROMPT_D16 (default on, 0 = off; lossy: KLD +0.00008 on the quality ruler, prompt -1.7 %, 22.12.2026): the down rows as BF16, the combine inside the next hc read as in Basalt's FP4 path
bool moe_d16() {
    static const bool on = moe_comb_vec() == 0 && (std::getenv("FLE_BASALT_PROMPT_D16") == nullptr || std::atoi(std::getenv("FLE_BASALT_PROMPT_D16")) != 0);
    return on;
}
// FLE_BASALT_PROMPT_SEL: the cells each prompt row attends to.  0: as before (3xTF32 scores, one histogram select a query over all its blocks); 1 (default): the same scores,
// the top-k as NInfer's partitioned radix select (qsa_topk_part.cu: the same ids) in Basalt's row windows; 2: the scores in BF16 MMA as well (qsa_select_bf16.cu: the
// operands rounded to BF16, so a near-tie can select another block)
int prompt_sel() {
    static const int v = std::getenv("FLE_BASALT_PROMPT_SEL") != nullptr ? std::max(0, std::min(2, std::atoi(std::getenv("FLE_BASALT_PROMPT_SEL")))) : 1;
    return v;
}
bool sel_pruef() {
    static const bool on = std::getenv("FLE_BASALT_PROMPT_SEL_PRUEF") != nullptr && std::strcmp(std::getenv("FLE_BASALT_PROMPT_SEL_PRUEF"), "1") == 0;
    return on;
}
// FLE_BASALT_PROMPT_D8 (default 0; lossy): the routed experts' output rows of NVFP4 layers as E4M3 codes with one power-of-two scale per 32 values (fp8_rows.cuh) in
// place of BF16: 2,112 instead of 4,096 bytes a row, written once and read once a layer.  Four significant bits a value: a relative error of about 2.5 % (RMS), next to
// the 14-15 % of a 4-bit down product.  1: on (needs FLE_BASALT_PROMPT_D16, else ignored)
bool moe_d8() {
    static const bool on = moe_d16() && std::getenv("FLE_BASALT_PROMPT_D8") != nullptr && std::atoi(std::getenv("FLE_BASALT_PROMPT_D8")) != 0;
    return on;
}
bool moe_fused_ok(const Layer& L);
#include "fle_prompt_fp4.cuh"   // NVFP4 experts (FLE_BASALT_PROMPT_FP4, FLE_BASALT_PROMPT_FP4_ACT)
// part k (0 gate, 1 up, 2 down) of ring slot x for a layer with E's strides: expert e at x_teil + e * stride
uint8_t* x_teil(const Prompt::XSlot& x, int k, const Experts& E) {
    if (x.t[0] != nullptr) return x.t[k];
    return x.p + (k > 0 ? (size_t) E.g_stride * NE : 0) + (k > 1 ? (size_t) E.u_stride * NE : 0);
}
// layer L with its experts in the ring slot x
Layer on_slot(const Layer& L, const Prompt::XSlot& s) {
    Layer x = L;
    Experts& E = x.experts;
    E.stage = false;
    E.gate = x_teil(s, 0, L.experts);
    E.up = x_teil(s, 1, L.experts);
    E.down = x_teil(s, 2, L.experts);
    return x;
}
int leihe_art() {   // FLE_BASALT_PROMPT_LEIHE, see fle_prompt.h
    static const int v = std::getenv("FLE_BASALT_PROMPT_LEIHE") != nullptr ? std::atoi(std::getenv("FLE_BASALT_PROMPT_LEIHE")) & 7 : 0;
    return v;
}
// The group of FLE's cache whose slots can carry the ring: n_ring times 256 experts of the largest layer, gate, up and down each in their own bank.  Among the groups with
// room (128 slots stay beside them) the one with the fewest bytes to bring back.  Sets the ring's places; false: the ring gets its own memory as before
bool leihe_planen(Prompt& P, int n_ring, std::string& why) {
    const Weights& W = *P.W;
    const MoeStage& S = W.stage;
    if (S.ctl == nullptr || S.own == nullptr || S.ctl->reserved[FLE_BASALT_MOECACHE_ASKS] != 1) { why = "this FLE does not ask for the slots before its own graph reads them"; return false; }
    if (!P.x_banks || P.x_order) { why = "it needs FLE_BASALT_PROMPT_BANKS=1 or 2"; return false; }
    size_t need[3] = {0, 0, 0};
    for (int il : P.x_il) {
        const Experts& E = W.layers[(size_t) il].experts;
        need[0] = std::max(need[0], (size_t) E.g_stride * NE);
        need[1] = std::max(need[1], (size_t) E.u_stride * NE);
        need[2] = std::max(need[2], (size_t) E.d_stride * NE);
    }
    size_t best = 0;
    int m_best = 0;
    for (int il : P.x_il) {
        const Experts& E = W.layers[(size_t) il].experts;
        const size_t st[3] = {(size_t) E.g_stride, (size_t) E.u_stride, (size_t) E.d_stride};
        int m = 0;
        for (int k = 0; k < 3; ++k) m = std::max(m, (int) ((need[k] + st[k] - 1) / st[k]));
        m = (m + 15) & ~15;
        if (E.n_slots < n_ring * m + 128) continue;
        const size_t cost = (size_t) n_ring * m * (st[0] + st[1] + st[2]);
        if (P.lh.G == nullptr || cost < best) { P.lh.G = &E; best = cost; m_best = m; }
    }
    if (P.lh.G == nullptr) { why = "no group of the cache has slots enough"; return false; }
    const Experts& G = *P.lh.G;
    P.lh.n = n_ring * m_best;
    P.lh.s0 = (G.n_slots - P.lh.n) & ~15;   // (a multiple of 16 slots: the places are 256-byte aligned relative to the banks)
    P.lh.own.assign((size_t) P.lh.n, -1);
    for (int i = 0; i < n_ring; ++i) {
        Prompt::XSlot& x = P.xs_[i];
        const size_t s = (size_t) (P.lh.s0 + i * m_best);
        x.t[0] = const_cast<uint8_t*>(G.gate) + s * G.g_stride;
        x.t[1] = const_cast<uint8_t*>(G.up) + s * G.u_stride;
        x.t[2] = const_cast<uint8_t*>(G.down) + s * G.d_stride;
        x.p = x.t[0];
    }
    P.lh.on = true;
    P.lh.pruef = (leihe_art() & 4) != 0;
    return true;
}

}  // namespace

// dense weights the chain takes: Q8_0 on the int8 tensor cores, any other block format of dequant_bf16.cu (Q6_K of the 24 GB quant) dequantized per product
static bool dense_ok(int t) { return t == kQ8_0 || t == basalt::kernels::kNativeI8Row || basalt::kernels::dequant_bf16_supported(t); }

// experts in host memory (FLE_BASALT_MOE_CACHE=1) stream through a ring of two layers; FLE_BASALT_PROMPT_STREAM=0: such a model keeps FLE's graph
static bool stream_on() {
    static const bool on = std::getenv("FLE_BASALT_PROMPT_STREAM") == nullptr || std::strcmp(std::getenv("FLE_BASALT_PROMPT_STREAM"), "0") != 0;
    return on;
}

bool prompt_lean() {
    static const bool on = env_on("FLE_BASALT_PROMPT_LEAN");
    return on;
}

// whether the chain takes these weights (types and places only, nothing allocated); native: a dense weight outside Q8_0
bool prompt_takes(const Weights& W, std::string& why, bool& native) {
    native = false;
    // what this path takes: every dense projection Q8_0 (or a format of dequant_bf16.cu), the experts in MMQ types, in FLE's stacked tensors or in page-locked host memory
    for (int il = 0; il < NL; ++il) {
        const Layer& L = W.layers[(size_t) il];
        auto need_q8 = [&](int t, const char* what) {
            if (!dense_ok(t)) { why = std::string("layer ") + std::to_string(il) + " " + what + " is " + type_name(t) + ", not a format of the prompt path"; return false; }
            native = native || (t != kQ8_0 && t != basalt::kernels::kNativeI8Row);
            return true;
        };
        if (L.qsa) {
            if (!need_q8(L.t_q, "attn_q") || (L.t_k != kBF16 && !need_q8(L.t_k, "attn_k")) || (L.t_v != kBF16 && !need_q8(L.t_v, "attn_v")) || !need_q8(L.t_o, "attn_output"))
                return false;
        } else if (!need_q8(L.t_q, "attn_qkv") || !need_q8(L.t_z, "attn_gate") || !need_q8(L.t_o, "ssm_out")) {
            return false;
        }
        if (!need_q8(L.shexp.gate_type, "shexp gate") || !need_q8(L.shexp.up_type, "shexp up") || !need_q8(L.shexp.down_type, "shexp down")) return false;
        const Experts& E = L.experts;
#if !__has_include("fle_prompt_fp4.cuh")   // the NVFP4 prompt path is not in this tree: MMQ would leave the matrix scales out
        if (E.nvfp4 && !E.nv_unit) { why = "layer " + std::to_string(il) + ": NVFP4 experts with matrix scales, which the MMQ prompt path does not know"; return false; }
#endif
        if (E.stage ? (!stream_on() || E.hg == nullptr || E.hu == nullptr || E.hd == nullptr) : (E.gate == nullptr || E.up == nullptr || E.down == nullptr)) { why = "layer " + std::to_string(il) + ": experts not resident in FLE's stacked tensors"; return false; }
        if (const char* r = nvfp4_refuse(L)) { why = "layer " + std::to_string(il) + ": " + r; return false; }
        for (int t : {E.gu_type, E.up_type, E.d_type})
            if (!PF::mmq::supported(t) || !PF::mmq::fits(t, t == E.d_type ? N : FF)) { why = std::string("layer ") + std::to_string(il) + ": expert type " + type_name(t) + " has no MMQ tile"; return false; }
        if (L.router == nullptr || L.shexp_gate == nullptr) { why = "router not BF16"; return false; }
        if (!L.qsa && (L.w_alpha == nullptr || L.w_beta == nullptr)) { why = "beta/alpha not BF16"; return false; }
    }
    if (W.ple1.key_bf16 == nullptr || W.ple1.value_bf16 == nullptr) { why = "PLE key/value not BF16"; return false; }
    if (!dense_ok(W.head.t_out) || W.head.w == nullptr) { why = std::string("output.weight is ") + type_name(W.head.t_out) + ", not a format of the prompt head"; return false; }
    return true;
}

// Rows of a hyper-connection slice (FLE_BASALT_PROMPT_HC_SLICE).  Two bounds: a slice's rows in the L2 (Basalt's formula, pull request #4022: R, the E4M3 image, lo and its
// image, 85 % of the L2 less the two matrices), and whole waves of the down product, whose 64 x 64 tiles give an SM the same work: 4 tiles for 64 rows, one an SM.
// (Recorded on 82 SMs, 25.12.2026: a 64 x 128 tile alone on an SM takes 39 us, so 22 of them for 700 rows take as long as 80 for 2,560.)
static int64_t hc_slice_rows(int gpu) {
    if (const char* e = std::getenv("FLE_BASALT_PROMPT_HC_SLICE"); e != nullptr && *e != 0) {
        const int v = std::atoi(e);
        return v <= 0 ? 0 : (int64_t) (v + 127) / 128 * 128;
    }
    int l2 = 0, sm = 0;
    CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, gpu));
    CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, gpu));
    const int64_t room = l2 > 0 ? ((int64_t) l2 * 17 / 20 - 2 * (int64_t) D * LR) / (3 * D + 5 * LR) : 640;
    const int64_t wave = std::max<int64_t>(256, (int64_t) sm / 4 * 64 / 128 * 128);
    const int64_t rows = room >= wave ? room / wave * wave : room / 128 * 128;
    return std::min<int64_t>(4096, std::max<int64_t>(256, rows));
}

static int hc_walk() {   // FLE_BASALT_PROMPT_HC_WALK
    static const int v = std::getenv("FLE_BASALT_PROMPT_HC_WALK") != nullptr ? std::atoi(std::getenv("FLE_BASALT_PROMPT_HC_WALK")) & 7 : 7;
    return v;
}

Prompt* prompt_make(const Weights& W, int gpu, cudaStream_t cs, const PromptIo& io, int Tmax, std::string& why) {
    std::unique_ptr<Prompt> up(new Prompt());
    Prompt& P = *up;
    P.W = &W;
    P.gpu = gpu;
    P.cs = cs;
    P.Tmax = Tmax;
    CK(cudaSetDevice(gpu));
    bool native = false;
    if (!prompt_takes(W, why, native)) return nullptr;
    if (!K::gdn_prompt_supported(128, 16, HV, 4)) { why = "gdn_prompt geometry"; return nullptr; }
    size_t f0 = 0, tot = 0, f1 = 0;
    cudaMemGetInfo(&f0, &tot);
    // the inject rows as BF16
    for (int il = 0; il < NL; ++il) {
        P.inj16[il][0] = hc8_bf16_rows(W.layers[(size_t) il].attn.inject, HC, D, P.owned);
        P.inj16[il][1] = hc8_bf16_rows(W.layers[(size_t) il].ffn.inject, HC, D, P.owned);
    }
    // FP8 copies of the hc matrices from FLE's F16 / BF16 tensors (Basalt's hc_fp8 section, built on the device)
    // opt-in (FLE_BASALT_PROMPT_HC8=1): measured 21.12. prefill +3.6 %, but KLD +0.00055 and the drafts' acceptance 0.681 -> 0.625 (decode -5.9 %)
    const bool f8_shared = !W.hc_f8.empty();   // FLE_BASALT_HC_FP8=1: the decode windows' E4M3 rows
    P.fp8 = f8_shared || (std::getenv("FLE_BASALT_PROMPT_HC8") != nullptr && std::strcmp(std::getenv("FLE_BASALT_PROMPT_HC8"), "1") == 0);
    for (int i = 0; i < NL * 2 && f8_shared; ++i) {
        const HcF8& f = W.hc_f8[(size_t) i];
        P.hcf[i / 2][i % 2] = Prompt::Hc8f{f.dq, f.uq, f.ds, f.us};
    }
    // one block for all of them (single allocations would each round up to the allocator's pages)
    const size_t half_bytes = a256((size_t) LR * D) + a256((size_t) LR * 2) + a256((size_t) D * LR) + a256((size_t) D * 2);
    uint8_t* slab = P.fp8 && !f8_shared ? P.dal<uint8_t>(half_bytes * NL * 2) : nullptr;
    for (int il = 0; il < NL && P.fp8 && !f8_shared; ++il) {
        for (int half = 0; half < 2; ++half) {
            const std::string pre = std::string("blk.") + std::to_string(il) + (half == 0 ? ".hc_attn_" : ".hc_ffn_");
            const TensorRef* tdi = W.find(pre + "down_inject.weight");
            const TensorRef* tup = W.find(pre + "up.weight");
            if (tdi == nullptr || tup == nullptr || (tdi->type != kF16 && tdi->type != kBF16) || (tup->type != kF16 && tup->type != kBF16) || tdi->ne[0] != D ||
                tup->ne[0] != LR || tup->ne[1] != D) {
                std::fprintf(stderr, "fle-basalt prompt: hc matrices of layer %d are not F16 / BF16 [8192]/[256]: FP8 hyper-connections off (BF16 path)\n", il);
                P.fp8 = false;
                break;
            }
            Prompt::Hc8f& f = P.hcf[il][half];
            uint8_t* at = slab + half_bytes * (size_t) (il * 2 + half);
            f.dq = at; at += a256((size_t) LR * D);
            f.ds = (uint16_t*) at; at += a256((size_t) LR * 2);
            f.uq = at; at += a256((size_t) D * LR);
            f.us = (uint16_t*) at;
            fp8_rows_kernel<<<LR, 256, 0, cs>>>((const uint16_t*) tdi->data, D, tdi->type == kBF16 ? 1 : 0, f.dq, f.ds);   // rows 0..255: down (256..259: inject)
            fp8_rows_kernel<<<D, 256, 0, cs>>>((const uint16_t*) tup->data, LR, tup->type == kBF16 ? 1 : 0, f.uq, f.us);
            CK(cudaGetLastError());
        }
    }
    const int64_t T = Tmax;
    if (P.fp8) {
        P.hc_rows = hc_slice_rows(gpu);
        const int64_t Th = P.hc_rows > 0 ? std::min(T, P.hc_rows) : T;
        P.xq8 = P.dal<uint8_t>((size_t) Th * D); P.xs = P.dal<float>((size_t) Th);
        P.lq8 = P.dal<uint8_t>((size_t) Th * LR); P.ls = P.dal<float>((size_t) Th);
        if (P.hc_rows > 0) std::fprintf(stderr, "fle-basalt prompt: hyper-connections in slices of %lld rows (FLE_BASALT_PROMPT_HC_SLICE), walking kernels %d (FLE_BASALT_PROMPT_HC_WALK)\n", (long long) P.hc_rows, hc_walk());
        else std::fprintf(stderr, "fle-basalt prompt: hyper-connections over whole chunks (FLE_BASALT_PROMPT_HC_SLICE=0)\n");
    }
    if (env_on("FLE_BASALT_PROMPT_R16") && (std::getenv("FLE_BASALT_PROMPT_CHECK") == nullptr || std::atoi(std::getenv("FLE_BASALT_PROMPT_CHECK")) <= 0)) {
        P.Rb = P.dal<uint16_t>((size_t) T * D);
        P.r_last = P.dal<float>((size_t) D);
    } else {
        P.Rf = P.dal<float>((size_t) T * D);
        P.Rb = (uint16_t*) P.Rf;
    }
    P.emb_cap = (size_t) T * N * (io.rows_bf16 ? 2 : 4);   // FP32 rows in buffers made for BF16 ones: prompt_run cuts its chunks
    P.emb = (float*) P.dal<uint8_t>(P.emb_cap);
    P.ple_emb = (float*) P.dal<uint8_t>(P.emb_cap);
    P.inj = P.dal<float>((size_t) T * HC);
    P.grs = P.dal<float>((size_t) T * HC);
    const bool schmal = prompt_schmal();
    if (!(schmal && P.fp8)) P.xn16 = P.dal<uint16_t>((size_t) T * D);   // (else inside the region, below: with FP8 hyper-connections only head_rows and the draft rows use it)
    P.lo = P.dal<float>((size_t) T * LR);
    P.lo16 = P.dal<uint16_t>((size_t) T * LR);
    P.up16 = P.dal<uint16_t>((size_t) D * LR);
    P.gated = P.dal<float>((size_t) PF::kUpMixMinT * D);   // only a chunk below kUpMixMinT rows takes the two-step up product
    {   // the FP32 mixed rows: only the K-quant and MMQ expert paths read them (and the tap)
        bool all_fp4 = true;
        for (const Layer& L : W.layers) all_fp4 = all_fp4 && nvfp4_fp4_ok(L);
        if (!(schmal && all_fp4) || std::getenv("FLE_BASALT_PROMPT_TAP") != nullptr) P.mixed = P.dal<float>((size_t) T * N);
    }
    P.mixed_bf = P.dal<uint16_t>((size_t) T * N);
    P.mixed_h = P.dal<uint16_t>((size_t) T * N);
    P.bo = P.dal<uint16_t>((size_t) T * N);
    P.steps = P.dal<int32_t>((size_t) T * K::kStepCount);
    P.posb = P.dal<int32_t>((size_t) T * (NH + NKV + IQ));
    P.d_skip = P.dal<int32_t>(4);
    P.plane_bytes = PF::q8::act_bytes(T, ZV);
    P.plane = P.dal<uint8_t>(P.plane_bytes);
    P.ident = P.dal<int32_t>((size_t) T * KT);
    PF::mmq::iota(P.ident, T * KT, cs);
    P.d_hidx = P.dal<int32_t>((size_t) T);
    CK(cudaHostAlloc((void**) &P.h_hidx, (size_t) T * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &P.h_ids, (size_t) T * KT * 4, cudaHostAllocDefault));
    P.pack_bytes = (size_t) 2 * T * KT * 4 + (size_t) (NE + 1) * 4 + 256 + (size_t) 4 * NE * 8;
    CK(cudaHostAlloc((void**) &P.h_pack, P.pack_bytes, cudaHostAllocDefault));
    P.d_pack = P.dal<uint8_t>(P.pack_bytes);
    const size_t n_step = (size_t) T * K::kStepCount, n_pos = (size_t) T * (NH + NKV + IQ);
    CK(cudaHostAlloc((void**) &P.h_steps, (n_step + n_pos + 4) * 4, cudaHostAllocDefault));
    std::memset(P.h_steps, 0, (n_step + n_pos + 4) * 4);
    P.h_pos = P.h_steps + n_step;
    P.h_skip = P.h_pos + n_pos;
    CK(cudaEventCreateWithFlags(&P.up_ev, cudaEventDisableTiming));
    P.async = env_on("FLE_BASALT_PROMPT_ASYNC");
    if (P.async) {
        CK(cudaStreamCreateWithFlags(&P.up_cs, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&P.ple_up, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&P.ple_done, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&P.next_up, cudaEventDisableTiming));
    }
    {
        size_t big = 0;
        for (int il = 0; il < NL; ++il) {
            const Experts& E = W.layers[(size_t) il].experts;
            if (!E.stage) continue;
            P.x_il.push_back(il);
            big = std::max(big, (size_t) (E.g_stride + E.u_stride + E.d_stride) * NE);
        }
        if (!P.x_il.empty()) {
            CK(cudaStreamCreateWithFlags(&P.x_cs, cudaStreamNonBlocking));
            P.x_ring = env_on("FLE_BASALT_PROMPT_RING");
            P.x_batch = env_on("FLE_BASALT_PROMPT_XBATCH");
            P.x_slot_bytes = big;
            const int n_slots = P.x_ring && P.x_il.size() == 1 ? 1 : 2;
            P.x_banks = W.stage.on && W.stage.res_all != nullptr && (std::getenv("FLE_BASALT_PROMPT_BANKS") == nullptr || std::atoi(std::getenv("FLE_BASALT_PROMPT_BANKS")) != 0);
            for (int il : P.x_il) {
                const Experts& E = W.layers[(size_t) il].experts;
                P.x_banks = P.x_banks && E.gate != nullptr && E.up != nullptr && E.down != nullptr && E.g_stride % 16 == 0 && E.u_stride % 16 == 0 && E.d_stride % 16 == 0;
            }
            P.x_check = std::getenv("FLE_BASALT_PROMPT_BANKS") != nullptr && std::atoi(std::getenv("FLE_BASALT_PROMPT_BANKS")) == 2;
            P.x_order = std::getenv("FLE_BASALT_PROMPT_BANKS") != nullptr && std::atoi(std::getenv("FLE_BASALT_PROMPT_BANKS")) == 3;
            for (int il : P.x_il) {   // the sums read 8-byte words
                const Experts& E = W.layers[(size_t) il].experts;
                P.x_order = P.x_order && E.g_stride % 8 == 0 && E.u_stride % 8 == 0 && E.d_stride % 8 == 0;
            }
            if (P.x_order) {
                P.x_sums = P.dal<unsigned long long>(P.x_il.size() * 2 * 3 * NE);
                P.x_ref.resize(P.x_il.size());
            }
            if (P.x_banks) P.x_res.assign((size_t) kLayers * NE, -1);
            std::string kein;
            const bool geliehen = (leihe_art() & 1) != 0 && leihe_planen(P, n_slots, kein);
            for (int i = 0; i < n_slots; ++i) {
                Prompt::XSlot& x = P.xs_[i];
                if (!geliehen) x.p = P.dal<uint8_t>(big);
                CK(cudaEventCreateWithFlags(&x.ready, cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&x.done, cudaEventDisableTiming));
            }
            if (geliehen) P.x_res_dev = P.dal<int32_t>((size_t) kLayers * NE);
            P.x_direkt = (leihe_art() & 2) != 0 && P.x_banks && !P.x_check && !P.x_order;
            if (geliehen)
                std::fprintf(stderr, "fle-basalt prompt: the ring borrows %d of %d slots of a group of FLE's MoE cache during prompts (FLE_BASALT_PROMPT_LEIHE=%d): %.0f MiB less on the card, "
                                     "%.0f MiB come back from host memory after a prompt\n", P.lh.n, P.lh.G->n_slots, leihe_art(), n_slots * big / 1048576.0,
                             (double) P.lh.n * (double) (P.lh.G->g_stride + P.lh.G->u_stride + P.lh.G->d_stride) / 1048576.0);
            else if ((leihe_art() & 1) != 0) std::fprintf(stderr, "fle-basalt prompt: FLE_BASALT_PROMPT_LEIHE: %s: the ring keeps %.0f MiB of its own\n", kein.c_str(), n_slots * big / 1048576.0);
            std::fprintf(stderr, "fle-basalt prompt: experts of %zu layers stream from host memory through %d slot(s) of %.1f MiB%s%s%s%s\n", P.x_il.size(), n_slots, big / 1048576.0,
                         P.x_banks ? ", those in FLE's MoE cache come from the card" : "", P.x_ring ? "" : ", FLE_BASALT_PROMPT_RING=0", P.x_batch ? ", copies batched" : "",
                         P.x_order ? "; ORDER CHECK on (FLE_BASALT_PROMPT_BANKS=3: poisoned slots, delayed copies)" : "");
        }
    }
    // the shared region: the largest of the attention halves (GDN; QSA with its score window and attention scratch), the MoE half, the PLE block; with prompt_lean only what
    // the paths of this model and these switches carve, and the PLE block in batches that fit
    const bool lean = prompt_lean(), slow = !lean || !attn_union() || attn_weg();
    bool fused_all = true;
    for (int il = 0; il < NL; ++il) {
        const Layer& L = W.layers[(size_t) il];
        P.fused[il] = L.experts.stage ? moe_fused_ok(on_slot(L, P.xs_[0])) && (P.xs_[1].p == nullptr || moe_fused_ok(on_slot(L, P.xs_[1]))) : moe_fused_ok(L);
        P.fp4[il] = nvfp4_fp4_ok(L);
        P.fused[il] = P.fused[il] || P.fp4[il];
        fused_all = fused_all && P.fused[il];
    }
    {
        const auto on = [](const char* name) { return std::getenv(name) != nullptr && std::strcmp(std::getenv(name), "1") == 0; };
        const bool one = attn_union() && !attn_weg();   // the union attention runs
        P.gate_in = one && env_on("FLE_BASALT_PROMPT_GATE");
        P.qkv16 = P.gate_in && on("FLE_BASALT_PROMPT_QKV16");
        for (const Layer& L : W.layers)
            if (L.qsa && (L.t_k == kBF16 || L.t_v == kBF16)) P.qkv16 = false;   // BF16 matrices: their product (cuBLAS) stores FP32 rows
        if (on("FLE_BASALT_PROMPT_IDX8")) {
            const size_t bq = dense_i8_bytes(IQ * ID, N), bk = dense_i8_bytes(ID, N);
            size_t n = 0;
            for (const Layer& L : W.layers) n += L.qsa ? 1 : 0;
            uint8_t* at = P.dal<uint8_t>(n * (bq + bk));
            for (int il = 0; il < NL; ++il) {
                const Layer& L = W.layers[(size_t) il];
                if (!L.qsa) continue;
                dense_i8_rows(kBF16, L.iq_proj, IQ * ID, N, at, cs);
                P.iq8[il] = at;
                at += bq;
                dense_i8_rows(kBF16, L.ik_proj, ID, N, at, cs);
                P.ik8[il] = at;
                at += bk;
            }
        }
    }
    P.attn_stride = (int64_t) K::qsa_decode_attn_scratch_floats(io.cap, io.S);
    const size_t attn_batch_bytes = a256((size_t) 256 * P.attn_stride * 4);   // attention in batches of up to 256 rows
    const size_t qsa = qsa_region_fixed(T, io.cap, slow, P.gate_in, P.qkv16) + a256(kScoreFloats * 4) + (slow ? attn_batch_bytes : 0);
    const size_t moe = std::max(lean && fused_all && moe_d16() ? moe_fused_region(T) : moe_region(T), std::max(moe_nvfp4_region(P, T), moe_kq_region(P, T)));
    const size_t ple_r = P.Rf == nullptr ? (size_t) D * 4 : 0;   // a batch's FP32 residual rows, in the region
    const size_t ple = ple_region(lean ? std::min<int64_t>(T, 512) : T) + a256((size_t) (lean ? std::min<int64_t>(T, 512) : T) * ple_r);
    P.region_bytes = std::max({gdn_region(T), qsa, moe, ple});
    P.ple_rows = std::min<int64_t>(T, (int64_t) ((P.region_bytes - 6 * 256) / (kPleRowBytes + ple_r)));
    {
        const char* e = std::getenv("FLE_BASALT_PROMPT_PLE_ROWS");
        const int n = e != nullptr && *e != 0 ? std::atoi(e) : 512;
        if (n > 0) P.ple_rows = std::min<int64_t>(P.ple_rows, std::max(64, n));
    }
    if (P.xn16 == nullptr) P.region_bytes = std::max(P.region_bytes, (size_t) T * D * 2);
    P.region = P.dal<uint8_t>(P.region_bytes);
    if (P.xn16 == nullptr) P.xn16 = (uint16_t*) P.region;   // its users run while nothing else lives in the region (head_rows, prompt_mtp_rows)
    // Basalt's Gemm: dequant / plane scratch of 16 Mi BF16 (the largest q8 plane set: qkv + z 12288 x 2048, or q|k|v 9216 x 2048), 32 MiB cuBLAS workspace
    if (!P.gemm.init(cs, (int64_t) 16 << 20, why)) throw std::runtime_error(why);   // no device memory or no cuBLAS handle: the ladder of fle_basalt_prompt_run tries a smaller chunk
    P.gemm.bind_i8(P.plane, P.plane_bytes);
    P.native = native;
    if (native) {
        constexpr int64_t kNat = (int64_t) 4 << 20;   // FP32 rows of a native product before they round to BF16 (512 rows of 8192)
        P.gemm.bind_native(P.dal<float>((size_t) kNat), kNat);
        std::fprintf(stderr, "fle-basalt prompt: dense weights outside Q8_0 (e.g. %s) are dequantized per product\n", type_name(W.layers[0].t_o));
    }
    P.mmq.reset(new PF::mmq::Context());
    P.prof = std::getenv("FLE_BASALT_PROMPT_PROF") != nullptr && std::strcmp(std::getenv("FLE_BASALT_PROMPT_PROF"), "0") != 0;
    {
        const Experts& E0 = W.layers[0].experts;
        for (const Layer& L : W.layers) {
            PF::mmq::load(L.experts.gu_type, FF, true);
            PF::mmq::load(L.experts.up_type, FF, true);
            PF::mmq::load(L.experts.d_type, N, true);
        }
        (void) E0;
    }
    CK(cudaDeviceSynchronize());   // cs, and the inject rows on the default stream, which cs does not wait for
    cudaMemGetInfo(&f1, &tot);
    std::fprintf(stderr, "fle-basalt prompt: stage 1b chain for chunks of %d rows: %.1f MiB device memory (region %.1f MiB: GDN %.0f, QSA %.0f, MoE %.0f, PLE %.0f), %.0f MiB free\n", Tmax,
                 ((double) f0 - (double) f1) / 1048576.0, P.region_bytes / 1048576.0, gdn_region(T) / 1048576.0, qsa / 1048576.0, moe / 1048576.0, ple / 1048576.0,
                 f1 / 1048576.0);
    std::fprintf(stderr, "fle-basalt prompt: block selection: %s (FLE_BASALT_PROMPT_SEL=%d)\n",
                 prompt_sel() == 0 ? "3xTF32 scores, histogram top-k" : prompt_sel() == 1 ? "3xTF32 scores, partitioned top-k" : "BF16 scores, partitioned top-k", prompt_sel());
    std::fprintf(stderr, "fle-basalt prompt: region sized for %s (FLE_BASALT_PROMPT_LEAN=%d: %s attention, %s experts), PLE batches of %lld rows, row uploads %s\n",
                 lean ? "the paths in use" : "every path", lean ? 1 : 0, attn_union() ? "union" : "decode", fused_all ? "fused" : "MMQ", (long long) P.ple_rows,
                 P.async ? "asynchronous (FLE_BASALT_PROMPT_ASYNC=1)" : "with a host wait");
    std::fprintf(stderr, "fle-basalt prompt: attention rows: gate %s (FLE_BASALT_PROMPT_GATE), q|k|v %s (FLE_BASALT_PROMPT_QKV16), indexer products %s (FLE_BASALT_PROMPT_IDX8), "
                         "FLE_BASALT_PROMPT_SCHMAL=%d%s%s\n",
                 P.gate_in ? "inside the attention kernel" : "in a kernel of its own", P.qkv16 ? "BF16" : "FP32", P.iq8[0] != nullptr || std::any_of(P.iq8, P.iq8 + NL, [](const void* p) { return p != nullptr; }) ? "int8 rows" : "BF16",
                 schmal ? 1 : 0, P.mixed == nullptr ? ", no FP32 mixed rows" : "", P.Rf == nullptr ? ", residual rows BF16 only (FLE_BASALT_PROMPT_R16)" : "");
    return up.release();
}

namespace {

// Diagnosis FLE_BASALT_PROMPT_TAP=PATH (default off): row `FLE_BASALT_PROMPT_TAP_ROW` (0) of the first prompt chunk, per layer, as FP32, in the record format of
// FLE_BASALT_DIAG_TAP (fle_shadow.cu: int32 call, T, il, nbytes, namelen; name; data), so the two can be compared name by name.
struct PTap {
    bool init = false;
    FILE* f = nullptr;
    int row = 0;
    bool on = false;
};
PTap g_ptap;
enum TapKind { kTapF32, kTapBF16, kTapF16, kTapI32 };
void ptap(Prompt& P, int il, const char* name, const void* base, int64_t row_elems, int64_t n, TapKind k) {
    if (!g_ptap.on) return;
    CK(cudaStreamSynchronize(P.cs));
    const size_t es = k == kTapF32 || k == kTapI32 ? 4 : 2;
    std::vector<uint8_t> raw((size_t) n * es);
    CK(cudaMemcpy(raw.data(), (const uint8_t*) base + (size_t) g_ptap.row * row_elems * es, raw.size(), cudaMemcpyDeviceToHost));
    std::vector<float> out((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        if (k == kTapF32 || k == kTapI32) std::memcpy(&out[(size_t) i], raw.data() + 4 * i, 4);
        else if (k == kTapBF16) { const uint32_t u = (uint32_t) ((const uint16_t*) raw.data())[i] << 16; std::memcpy(&out[(size_t) i], &u, 4); }
        else out[(size_t) i] = __half2float(__ushort_as_half(((const uint16_t*) raw.data())[i]));
    }
    const int32_t head[5] = {0, 0, il, (int32_t) (n * 4), (int32_t) std::strlen(name)};
    std::fwrite(head, 4, 5, g_ptap.f);
    std::fwrite(name, 1, (size_t) head[4], g_ptap.f);
    std::fwrite(out.data(), 4, out.size(), g_ptap.f);
    std::fflush(g_ptap.f);
}

// E4M3 hyper-connections in slices of P.hc_rows rows (as Basalt's prefill/layer.cpp since pull request #4022, MIT): the write of the previous half (bo, or cb: the MoE half's
// parts; neither: no write) with this half's read, the down product and the up mix for one slice after the other.  The rows between the kernels (xq8, lo, lq8, the scales) are
// one slice's, each kernel's arithmetic is a row's own: the same bits as over the whole chunk.
void hc_slices(Prompt& P, const HcHalf& H, const uint16_t* inj16, int64_t T, const uint16_t* bo, const PF::HcCombine* cb, bool want_f32, const Prompt::Hc8f& f) {
    cudaStream_t cs = P.cs;
    const int64_t n = (T + P.hc_rows - 1) / P.hc_rows, step = std::min(P.hc_rows, ((T + n - 1) / n + 127) / 128 * 128);   // even slices, whole tiles of the up mix
    for (int64_t r = 0; r < T; r += step) {
        const int64_t m = std::min(step, T - r);
        PF::HcCombine c;
        if (cb != nullptr) {
            c = *cb;   // (the expert rows are addressed by slot: only the tokens' own rows move)
            c.slot += r * c.k; c.w += r * c.k; c.shared += r * N; c.sg += r;
        }
        if (r > 0) pmark(P, bo != nullptr || cb != nullptr ? "hc write" : "hc read+down+up");
        PF::hc_read_f8(P.Rb + r * D, cb == nullptr && bo != nullptr ? bo + r * N : nullptr, P.inj + r * HC, H.norm, inj16, EPS, P.grs, P.xq8, P.xs, m, cs, cb != nullptr ? &c : nullptr,
                       true, (hc_walk() & 1) != 0);
        pmark(P, "hc down");
        K::Fp8A8Gemm fg;
        fg.x = P.xq8; fg.x_scales = P.xs; fg.w = f.dq; fg.w_scales = f.ds; fg.rows = LR; fg.k = D; fg.tokens = (int) m; fg.fine = true;
        K::fp8_a8_gemm_f32(fg, P.lo, cs);
        pmark(P, "hc silu+up+mix");
        PF::gr_up_mix_f8(P.lo, P.lq8, P.ls, f.uq, f.us, (const uint16_t*) P.Rb + r * D, P.grs, H.norm, want_f32 ? P.mixed + r * N : nullptr, P.mixed_bf + r * N, P.mixed_h + r * N, m, cs,
                         (hc_walk() & 2) != 0);
    }
}

// the hc read of one half (unless the previous write already did it), its down product, the SiLU and the up product with the mix
void hc_half(Prompt& P, const HcHalf& H, const uint16_t* inj16, int64_t T, bool normed, bool want_f32, const Prompt::Hc8f* f8 = nullptr) {
    cudaStream_t cs = P.cs;
    const bool ready = P.hc_ready && normed;   // hc_slices behind the previous half did all of it
    P.hc_ready = false;
    if (ready) return;
    pmark(P, "hc read+down+up");
    if (f8 != nullptr && P.hc_rows > 0 && !normed) {
        hc_slices(P, H, inj16, T, nullptr, nullptr, want_f32, *f8);
        return;
    }
    if (f8 != nullptr) {   // FP8: the read's E4M3 image, the down product on the FP8 tensor cores, SiLU + E4M3 + up + mix in one kernel (Basalt's 2048-wide chain)
        float* m32 = want_f32 ? P.mixed : nullptr;
        if (!normed) PF::hc_read_f8(P.Rb, nullptr, P.inj, H.norm, inj16, EPS, P.grs, P.xq8, P.xs, T, cs, nullptr, false, (hc_walk() & 1) != 0);
        pmark(P, "hc down");
        K::Fp8A8Gemm fg;
        fg.x = P.xq8; fg.x_scales = P.xs; fg.w = f8->dq; fg.w_scales = f8->ds; fg.rows = LR; fg.k = D; fg.tokens = (int) T;
        K::fp8_a8_gemm_f32(fg, P.lo, cs);
        pmark(P, "hc silu+up+mix");
        PF::gr_up_mix_f8(P.lo, P.lq8, P.ls, f8->uq, f8->us, (const uint16_t*) P.Rb, P.grs, H.norm, m32, P.mixed_bf, P.mixed_h, T, cs, (hc_walk() & 2) != 0);
        return;
    }
    if (!normed) PF::hc_read(P.Rb, nullptr, P.inj, H.norm, inj16, EPS, P.grs, P.xn16, nullptr, nullptr, T, cs);
    pmark(P, "hc down");
    P.gemm.bf16_w(P.xn16, (const uint16_t*) H.down.key, P.lo, T, LR, D);
    pmark(P, "hc silu+up+mix");
    PF::gr_silu(P.lo, P.lo16, T, cs);
    float* m32 = want_f32 ? P.mixed : nullptr;
    // the up rows as BF16 with the copy's own group size (Gemm::bf16_rows / bf16_w would read FLE's 16-value up scales as 32-value groups)
    if (H.up.rows != D || H.up.cols != LR || H.up.q == nullptr || H.up.s == nullptr) throw std::runtime_error("prompt: hc up copy is not [8192][256]");
    hc8g_bf16_kernel<<<(unsigned) (((int64_t) D * LR + 255) / 256), 256, 0, cs>>>(H.up.q, H.up.s, LR, H.up.srow, H.up.g, (int64_t) D * LR, P.up16);
    CK(cudaGetLastError());
    if (T >= PF::kUpMixMinT && PF::gr_up_mix(P.lo16, P.up16, (const uint16_t*) P.Rb, P.grs, H.norm, m32, P.mixed_bf, T, cs, P.mixed_h)) return;
    P.gemm.bf16(P.lo16, P.up16, P.gated, T, D, LR);
    PF::gr_mix_r((const uint16_t*) P.Rb, P.grs, H.norm, P.gated, m32, P.mixed_bf, T, cs, P.mixed_h);
}

// one X against dense weights of FLE's formats `types` (one per output): the Q8_0 ones in one int8 product, the others one by one (Store / StoreBF16)
void q8(Prompt& P, const uint16_t* X, int64_t T, int64_t Kin, std::initializer_list<PF::Gemm::Q8Out> outs, PF::q8::Epilogue epi, std::initializer_list<int> types) {
    std::vector<PF::Gemm::Q8Out> v;
    std::vector<PF::Gemm::I8Out> vi;   // FLE_BASALT_DENSE_I8: int8 rows, X rounded to int8 once a token (i8_gemm.cu)
    const int* t = types.begin();
    for (const PF::Gemm::Q8Out& o : outs) {
        const int ty = *t++;
        const void* rows = ty == K::kNativeI8Row ? o.W_blocks : P.W->i8_plane(o.W_blocks);
        if (rows != nullptr) vi.push_back({rows, (const uint8_t*) rows + (size_t) o.N * (size_t) Kin, o.N, o.Y, o.ldy});
        else if (ty == kQ8_0) v.push_back(o);
        else if (epi == PF::q8::Epilogue::StoreBF16) P.gemm.native_bf16(X, ty, o.W_blocks, (uint16_t*) o.Y, T, o.N, Kin, o.ldy);
        else P.gemm.native(X, ty, o.W_blocks, (float*) o.Y, T, o.N, Kin, o.ldy);
    }
    if (!v.empty()) P.gemm.q8_multi(X, T, Kin, v.data(), (int) v.size(), epi);
    if (!vi.empty())
        P.gemm.i8_multi(X, 1, T, Kin, vi.data(), (int) vi.size(), epi == PF::q8::Epilogue::StoreBF16 ? PF::i8::Epilogue::StoreBF16 : PF::i8::Epilogue::Store);
}

// ---- states inside the chunk (PromptOut::n_save): the recurrences run in slices that end at the rows asked for, as a call cut there would, and the state goes out in between
constexpr size_t kSaveFloats = (kRowS + kRowR + 127) & ~(size_t) 127;   // a buffer: a GDN layer's two rows, or the PLE history
static_assert(kRowPle <= kSaveFloats, "the PLE history does not fit a save buffer");
void save_begin(Prompt& P, const PromptOut& out) {
    P.sv = out.n_save > 0 ? &out : nullptr;
    P.sv_asked = 0;
    if (P.sv == nullptr || P.sv_cs != nullptr) return;
    P.sv_buf = P.dal<float>(kSaveFloats * Prompt::kSaves);
    for (int i = 0; i < Prompt::kSaves; ++i) {
        CK(cudaEventCreateWithFlags(&P.sv_full[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&P.sv_free[i], cudaEventDisableTiming));
    }
    CK(cudaStreamCreateWithFlags(&P.sv_cs, cudaStreamNonBlocking));
}
// the chunk's slices: from row t0 up to the next state or the end of the chunk; k = that state (-1: none ends the slice)
struct SaveCuts {
    const Prompt& P;
    int64_t T;
    int next = 0;
    SaveCuts(const Prompt& p, int64_t t) : P(p), T(t) {
        while (P.sv != nullptr && next < P.sv->n_save && P.sv->save_rows[next] <= P.sv_off) ++next;
    }
    int64_t end(int64_t t0, int64_t most, int& k) {   // most: the longest slice the caller takes
        const int64_t row = P.sv != nullptr && next < P.sv->n_save ? P.sv->save_rows[next] - P.sv_off : T + 1;
        const int64_t t1 = std::min(std::min(T, row), t0 + most);
        k = t1 == row ? next++ : -1;
        return t1;
    }
};
// the state the chain holds now is state k: layer il's rows (il < 0: the PLE history) through a buffer to the caller's memory; the chain does not wait for the bus
void save_state(Prompt& P, const float* arena, int il, int k) {
    const fle_basalt_cells& c = P.sv->save_cells[k];
    for (; P.sv_asked <= k; ++P.sv_asked)
        if (P.sv->save_ready != nullptr) P.sv->save_ready(P.sv->save_user, P.sv_asked);
    const int i = P.sv_at;
    P.sv_at = (P.sv_at + 1) % Prompt::kSaves;
    float* b = P.sv_buf + (size_t) i * kSaveFloats;
    CK(cudaStreamWaitEvent(P.cs, P.sv_free[i], 0));   // (no-op before the first record)
    if (il >= 0) state_row_gdn(arena, b, b + kRowS, c.replay != 0, P.cs);
    else state_row_ple(arena, b, c.replay != 0, P.cs);
    CK(cudaEventRecord(P.sv_full[i], P.cs));
    CK(cudaStreamWaitEvent(P.sv_cs, P.sv_full[i], 0));
    if (il >= 0) {
        CK(cudaMemcpyAsync((void*) c.s[il], b, kRowS * 4, cudaMemcpyDeviceToHost, P.sv_cs));
        CK(cudaMemcpyAsync((void*) c.r[il], b + kRowS, kRowR * 4, cudaMemcpyDeviceToHost, P.sv_cs));
    } else {
        CK(cudaMemcpyAsync((void*) c.ple_hist, b, kRowPle * 4, cudaMemcpyDeviceToHost, P.sv_cs));
    }
    CK(cudaEventRecord(P.sv_free[i], P.sv_cs));
    ++P.n_saved;
}

void gdn_half(Prompt& P, const Layer& L, const PromptIo& io, int il, int64_t T) {
    cudaStream_t cs = P.cs;
    Carve cv{P.region, P.region + P.region_bytes};
    uint16_t* qkv = cv.take<uint16_t>((size_t) T * C);
    uint16_t* z = cv.take<uint16_t>((size_t) T * ZV);
    float* ab = cv.take<float>((size_t) T * 2 * HV);
    float* gate = cv.take<float>((size_t) T * HV);
    float* beta = cv.take<float>((size_t) T * HV);
    uint16_t* y = cv.take<uint16_t>((size_t) T * ZV);
    uint16_t* yn = cv.take<uint16_t>((size_t) T * ZV);
    void* work = cv.take<uint8_t>(K::gdn_work_bytes(T, HV));
    pmark(P, "gdn qkv+z");
    q8(P, P.mixed_h, T, N, {{L.wq, C, qkv, 0}, {L.wz, ZV, z, 0}}, PF::q8::Epilogue::StoreBF16, {L.t_q, L.t_z});
    const PF::Gemm::BF16Seg segs[2] = {{L.w_alpha, ab, HV, 2 * HV}, {L.w_beta, ab + HV, HV, 2 * HV}};
    P.gemm.bf16_multi(P.mixed_bf, segs, 2, T, N);
    pmark(P, "gdn ab+gates+recurrence");
    K::gdn_gates(ab, L.dt, L.ssm_a, gate, beta, T, cs, HV);
    float* state = io.gdn + io.gdn_floats * (size_t) io.gi[il];
    float* conv = state + io.gdn_s_floats;
    if (const void* wo8 = L.t_o == K::kNativeI8Row ? L.wo : P.W->i8_plane(L.wo)) {   // FLE_BASALT_DENSE_I8: the closing norm writes ssm_out's int8 input rows itself (Basalt's gdn.cpp)
        SaveCuts cuts(P, T);
        for (int64_t t0 = 0; t0 < T;) {   // one slice, unless a state is wanted inside the chunk
            int k = -1;
            const int64_t t1 = cuts.end(t0, T, k);
            K::gdn_recurrence_bf16(state, conv, qkv + t0 * C, L.conv_w, gate + t0 * HV, beta + t0 * HV, z + t0 * ZV, L.gamma, EPS, work, y, t1 - t0, cs, K::GdnGate::Sigmoid,
                                   nullptr, nullptr, nullptr, nullptr, HV, (int8_t*) P.gemm.i8_plane() + t0 * ZV, PF::i8::plane_scales(P.gemm.i8_plane(), T, ZV) + t0);
            if (k >= 0) save_state(P, state, il, k);
            t0 = t1;
        }
        pmark(P, "gdn out");
        const PF::Gemm::I8Out o{wo8, (const uint8_t*) wo8 + (size_t) N * ZV, N, P.bo, 0};
        P.gemm.i8_multi(nullptr, 1, T, ZV, &o, 1, PF::i8::Epilogue::StoreBF16);
        return;
    }
    // yn: the normed rows rounded to BF16 and stored as FP16, ssm_out's input
    SaveCuts cuts(P, T);
    for (int64_t t0 = 0; t0 < T;) {
        int k = -1;
        const int64_t t1 = cuts.end(t0, T, k);
        K::gdn_recurrence_bf16(state, conv, qkv + t0 * C, L.conv_w, gate + t0 * HV, beta + t0 * HV, z + t0 * ZV, L.gamma, EPS, work, y, t1 - t0, cs, K::GdnGate::Sigmoid, nullptr,
                               nullptr, nullptr, nullptr, HV, nullptr, nullptr, yn + t0 * ZV);
        if (k >= 0) save_state(P, state, il, k);
        t0 = t1;
    }
    pmark(P, "gdn out");
    q8(P, yn, T, ZV, {{L.wo, N, P.bo, 0}}, PF::q8::Epilogue::StoreBF16, {L.t_o});
}

// FLE_BASALT_PROMPT_SEL=0: block scores and the top-k cells, in row windows (a window's score rows are as wide as its last row reaches)
void select_before(Prompt& P, const PromptIo& io, int il, int64_t T, const float* qidx, float* scores, int32_t* sel) {
    cudaStream_t cs = P.cs;
    const K::QsaShapes& S = io.S;
    const int64_t cap = io.cap;
    for (int64_t t0 = 0; t0 < T;) {
        // the widest row of the window decides the stride: take rows while they fit the score buffer
        int64_t t1 = t0;
        int64_t stride = 0;
        while (t1 < T) {
            const int64_t w = (int64_t) P.h_steps[(size_t) t1 * K::kStepCount + K::kStepNBid] + 1;
            const int64_t sw = std::max(stride, w);
            if ((t1 - t0 + 1) * sw > (int64_t) kScoreFloats) break;
            stride = sw;
            ++t1;
        }
        if (t1 == t0) throw std::runtime_error("prompt: a score row does not fit the score buffer");
        const int64_t nb = t1 - t0;
        const int32_t* st0 = P.steps + t0 * K::kStepCount;
        // the scores on tensor cores (3xTF32, the prompt path's scorer; FLE_BASALT_PROMPT_TC=0: the decode path's FP32 warp scorer)
        static const bool tc = std::getenv("FLE_BASALT_PROMPT_TC") == nullptr || std::strcmp(std::getenv("FLE_BASALT_PROMPT_TC"), "0") != 0;
        if (!(tc && K::qsa_block_scores_tc(io.idx_pooled[il], (int64_t) ID, io.idx_dead[il], qidx + t0 * IQ * ID, st0, nb, stride, S, scores, cs, stride)))
            K::qsa_block_scores(io.idx_pooled[il], (int64_t) ID, io.idx_dead[il], qidx + t0 * IQ * ID, st0, nb, stride, S, scores, cs, stride, true);
        K::qsa_block_topk(scores, st0, nb, stride, cap, S, sel + t0 * cap, cs, stride);
        t0 = t1;
    }
}

// FLE_BASALT_PROMPT_SEL=1|2, Basalt's rule (src/models/qwen4exp/prefill/qsa.cpp): score rows as wide as the chunk's last query reaches, a window's scores (24 MiB) stay in
// the L2 between the scorer and the select.  cand: the candidates of queries with more than 4096 blocks (a smaller buffer takes fewer queries a launch)
void select_part(Prompt& P, const PromptIo& io, int il, int64_t T, const float* qidx, float* scores, int32_t* sel, void* cand, size_t cand_bytes, bool bf16) {
    cudaStream_t cs = P.cs;
    const K::QsaShapes& S = io.S;
    const int64_t cap = io.cap;
    const int64_t last = P.h_steps[(size_t) (T - 1) * K::kStepCount + K::kStepNBid];   // the block counts rise with the position
    const int64_t cols = (last + 2 + 63) / 64 * 64;
    constexpr int64_t kWindowScoreBytes = 24ll << 20;
    if (cols > (int64_t) kScoreFloats) throw std::runtime_error("prompt: a score row does not fit the score buffer");
    int64_t win = std::min<int64_t>(std::min<int64_t>((int64_t) kScoreFloats / cols, kWindowScoreBytes / (cols * 4)) / 256 * 256, 4096);
    if (win < 256) win = std::min<int64_t>(256, (int64_t) kScoreFloats / cols);
    for (int64_t t0 = 0; t0 < T; t0 += win) {
        const int64_t nb = std::min(win, T - t0);
        const int32_t* st0 = P.steps + t0 * K::kStepCount;
        const int64_t active = (int64_t) P.h_steps[(size_t) (t0 + nb - 1) * K::kStepCount + K::kStepNBid] + 1;
        const float* q0 = qidx + t0 * IQ * ID;
        if (!(bf16 && K::qsa_block_scores_bf16(io.idx_pooled[il], (int64_t) ID, io.idx_dead[il], q0, st0, nb, cols, S, scores, cs, active)) &&
            !K::qsa_block_scores_tc(io.idx_pooled[il], (int64_t) ID, io.idx_dead[il], q0, st0, nb, cols, S, scores, cs, active))
            K::qsa_block_scores(io.idx_pooled[il], (int64_t) ID, io.idx_dead[il], q0, st0, nb, cols, S, scores, cs, active, true);
        if (!K::qsa_block_topk_part(scores, st0, nb, cols, cap, S, sel + t0 * cap, cand, cand_bytes, cs, active))
            K::qsa_block_topk(scores, st0, nb, cols, cap, S, sel + t0 * cap, cs, active);
    }
}

// FLE_BASALT_PROMPT_SEL_PRUEF=1: the selection of FLE_BASALT_PROMPT_SEL=0 for the same rows, compared on the host
void select_check(Prompt& P, const PromptIo& io, int il, int64_t T, const float* qidx, float* scores, const int32_t* sel) {
    if (P.sel_ref == nullptr) P.sel_ref = P.dal<int32_t>((size_t) P.Tmax * io.cap);
    select_before(P, io, il, T, qidx, scores, P.sel_ref);
    std::vector<int32_t> a((size_t) T * io.cap), b((size_t) T * io.cap);
    CK(cudaMemcpyAsync(a.data(), sel, a.size() * 4, cudaMemcpyDeviceToHost, P.cs));
    CK(cudaMemcpyAsync(b.data(), P.sel_ref, b.size() * 4, cudaMemcpyDeviceToHost, P.cs));
    CK(cudaStreamSynchronize(P.cs));
    for (int64_t t = 0; t < T; ++t) {
        const int w = P.h_steps[(size_t) t * K::kStepCount + K::kStepWidth];
        const int32_t *x = a.data() + t * io.cap, *y = b.data() + t * io.cap;   // ascending cells
        ++P.sel_rows;
        P.sel_cells += (uint64_t) w;
        if (std::memcmp(x, y, (size_t) w * 4) == 0) continue;
        ++P.sel_bad_rows;
        for (int i = 0, j = 0; i < w; ++i) {
            while (j < w && y[j] < x[i]) ++j;
            P.sel_bad_cells += j >= w || y[j] != x[i];
        }
    }
}

void qsa_half(Prompt& P, const Layer& L, const PromptIo& io, int il, int64_t pos0, int64_t T, int n_skip) {
    cudaStream_t cs = P.cs;
    const K::QsaShapes& S = io.S;
    const K::RopeScaling& rs_ = K::rope_scaling();
    const int64_t cap = io.cap;
    Carve cv{P.region, P.region + P.region_bytes};
    const bool r16 = P.qkv16;                       // q | k | v as BF16 rows, else FP32
    const size_t vh = r16 ? 1 : 2;                  // 16-bit words a value
    uint16_t* Qf = cv.take<uint16_t>((size_t) T * NH * 2 * HD * vh);
    uint16_t* Kc = cv.take<uint16_t>((size_t) T * NKV * HD * vh);
    uint16_t* Vc = cv.take<uint16_t>((size_t) T * NKV * HD * vh);
    uint16_t* qcur = cv.take<uint16_t>((size_t) T * NH * HD * (P.gate_in ? 1 : 2));   // the queries: FP16 for the gated attention kernel, else FP32
    float* raw = cv.take<float>((size_t) T * ID);
    float* qidx = cv.take<float>((size_t) T * IQ * ID);
    int32_t* sel = cv.take<int32_t>((size_t) T * cap);
    float* scores = cv.take<float>(kScoreFloats);
    uint8_t* const cand = cv.at;   // what follows is written from the attention on: until then it holds the selection's candidates
    const bool weg = attn_weg(), union_on = attn_union(), slow = !union_on || weg;   // slow: the decode attention's buffers
    float* attn32 = slow ? cv.take<float>((size_t) T * NH * HD) : nullptr;
    float* attnu = P.gate_in ? nullptr : cv.take<float>((size_t) T * NH * HD);   // the attention before the gate
    uint16_t* attn_h = cv.take<uint16_t>((size_t) T * NH * HD);
    void* utiles = cv.take<uint8_t>(fle_basalt_pattn::union_scratch_bytes(T));
    const size_t left = (size_t) (cv.end - cv.at);
    const int64_t ab_rows = slow ? std::max<int64_t>(1, std::min<int64_t>(256, (int64_t) (left / 4 - 64) / std::max<int64_t>(P.attn_stride, 1))) : 1;
    float* ascratch = slow ? cv.take<float>((size_t) ab_rows * P.attn_stride) : nullptr;
    pmark(P, "qsa proj");
    // the projections: q | k | v Q8_0 in one product, the indexer's two BF16 (or int8 rows against the plane that product rounded)
    if (r16) {
        q8(P, P.mixed_h, T, N, {{L.wq, NH * 2 * HD, Qf, 0}, {L.wk, NKV * HD, Kc, 0}, {L.wv, NKV * HD, Vc, 0}}, PF::q8::Epilogue::StoreBF16, {L.t_q, L.t_k, L.t_v});
    } else if (L.t_k == kBF16 || L.t_v == kBF16) {   // the 16 GB quants keep K / V as BF16
        q8(P, P.mixed_h, T, N, {{L.wq, NH * 2 * HD, Qf, 0}}, PF::q8::Epilogue::Store, {L.t_q});
        for (int i = 0; i < 2; ++i) {
            const void* w = i == 0 ? L.wk : L.wv;
            const int t = i == 0 ? L.t_k : L.t_v;
            float* y = (float*) (i == 0 ? Kc : Vc);
            if (t == kBF16) P.gemm.bf16(P.mixed_bf, (const uint16_t*) w, y, T, NKV * HD, N);
            else q8(P, P.mixed_h, T, N, {{w, NKV * HD, y, 0}}, PF::q8::Epilogue::Store, {t});
        }
    } else {
        q8(P, P.mixed_h, T, N, {{L.wq, NH * 2 * HD, Qf, 0}, {L.wk, NKV * HD, Kc, 0}, {L.wv, NKV * HD, Vc, 0}}, PF::q8::Epilogue::Store, {L.t_q, L.t_k, L.t_v});
    }
    if (P.iq8[il] != nullptr) {
        // the plane still holds mixed_h's int8 rows when the product above read int8 rows only (Basalt's order: qsa.cpp)
        const auto i8 = [&](const void* w, int t) { return t == K::kNativeI8Row || P.W->i8_plane(w) != nullptr; };
        const bool in_plane = i8(L.wq, L.t_q) && i8(L.wk, L.t_k) && i8(L.wv, L.t_v);
        const PF::Gemm::I8Out o[2] = {{P.iq8[il], (const uint8_t*) P.iq8[il] + (size_t) (IQ * ID) * N, IQ * ID, qidx, 0},
                                      {P.ik8[il], (const uint8_t*) P.ik8[il] + (size_t) ID * N, ID, raw, 0}};
        P.gemm.i8_multi(in_plane ? nullptr : P.mixed_h, 1, T, N, o, 2, PF::i8::Epilogue::Store);
    } else {
        P.gemm.bf16(P.mixed_bf, L.iq_proj, qidx, T, IQ * ID, N);
        P.gemm.bf16(P.mixed_bf, L.ik_proj, raw, T, ID, N);
    }
    pmark(P, "qsa kv+indexer+q");
    // K (normed, roped, rotated like FLE's cells) and V as q8_0 into FLE's cells; rows before n_skip stay FLE's
    if (r16) {
        fle_basalt_prows::kv_rows_bf16(Kc, Vc, L.k_norm, (void*) io.k[il], (void*) io.v[il], io.kv_row_bytes, pos0, T, n_skip, NKV, io.rot, EPS, rs_, cs);
    } else {
        K::QsaDecKvPost kp;
        kp.kcur = (float*) Kc; kp.vcur = (const float*) Vc; kp.pos_k = P.posb + T * NH; kp.k_norm = L.k_norm; kp.steps = P.steps;
        kp.k_fq8 = (uint8_t*) io.k[il]; kp.v_fq8 = (uint8_t*) io.v[il]; kp.fq8_row_bytes = io.kv_row_bytes; kp.fq8_skip = P.d_skip; kp.fq8_rot = io.rot;
        kp.max_cells = (int) io.max_cells; kp.eps = EPS; kp.part = 1;
        K::qsa_dec_kv_post(kp, (int) T, S, rs_, cs);
    }
    // the indexer state over the T raw keys, then FLE's indexer rows (raw key, pooled key of each closed block)
    const K::QsaIndexerBuffers ib{io.idx_tail[il], io.idx_dead[il], io.idx_pooled[il], ID, io.idx_block_pos[il]};
    K::native_qsa_indexer_append_batch(raw, T, pos0, 0, L.ik_norm, EPS, ib, S, io.max_cells, rs_, cs);
    fle_basalt_q8::idx_cells_write_q8(raw, io.idx_pooled[il], (void*) io.idx[il], io.idx_row_bytes, pos0, n_skip, (int) T, cs);
    // the queries (rotated like FLE's K cells) and the indexer queries (never rotated)
    {
        K::QsaDecQPost qp;
        qp.q_full = (const float*) Qf; qp.qcur = (float*) qcur; qp.pos_q = P.posb; qp.q_norm = L.q_norm; qp.q_idx = qidx;
        qp.pos_i = P.posb + T * (NH + NKV); qp.idx_q_norm = L.iq_norm; qp.eps = EPS; qp.rot = (io.rot & 1) != 0; qp.part = 1;
        if (P.gate_in) fle_basalt_prows::q_rows_f16(Qf, r16, L.q_norm, qcur, pos0, T, NH, qp.rot, EPS, rs_, cs);
        else K::qsa_dec_q_post(qp, (int) T, S, rs_, cs);
        qp.rot = false; qp.part = 2;
        K::qsa_dec_q_post(qp, (int) T, S, rs_, cs);
    }
    pmark(P, "qsa select");
    if (prompt_sel() == 0) select_before(P, io, il, T, qidx, scores, sel);
    else select_part(P, io, il, T, qidx, scores, sel, cand, (size_t) (P.region + P.region_bytes - cand), prompt_sel() >= 2);
    if (sel_pruef()) select_check(P, io, il, T, qidx, scores, sel);
    pmark(P, "qsa attention");
    static const bool gate8 = std::getenv("FLE_BASALT_PROMPT_GATE") == nullptr || std::atoi(std::getenv("FLE_BASALT_PROMPT_GATE")) >= 2;
    const void* wo8 = L.t_o == K::kNativeI8Row ? L.wo : P.W->i8_plane(L.wo);
    if (P.gate_in && gate8 && wo8 != nullptr) {   // the attention rounds the output projection's int8 rows itself, as gdn_half's closing norm does
        void* plane = P.gemm.i8_plane();
        fle_basalt_pattn::union_attn(qcur, io.k[il], io.v[il], io.kv_row_bytes, (io.rot & 2) != 0, sel, P.steps, cap, T, NKV, Qf, r16, nullptr, attn_h, utiles, cs,
                                     (int8_t*) plane, PF::i8::plane_scales(plane, T, NH * HD));
        pmark(P, "qsa out");
        const PF::Gemm::I8Out o{wo8, (const uint8_t*) wo8 + (size_t) N * (NH * HD), N, P.bo, 0};
        P.gemm.i8_multi(nullptr, 1, T, NH * HD, &o, 1, PF::i8::Epilogue::StoreBF16);
        return;
    }
    if (!weg && union_on) {
        fle_basalt_pattn::union_attn(qcur, io.k[il], io.v[il], io.kv_row_bytes, (io.rot & 2) != 0, sel, P.steps, cap, T, NKV, Qf, r16, attnu, attn_h, utiles, cs);
    } else if (!weg) {
        K::QsaAttnPools pools;
        pools.k_fq8 = (const uint8_t*) io.k[il]; pools.v_fq8 = (const uint8_t*) io.v[il]; pools.fq8_row_bytes = io.kv_row_bytes; pools.fq8_vrot = (io.rot & 2) != 0;
        for (int64_t t0 = 0; t0 < T; t0 += ab_rows) {
            const int64_t nb = std::min(ab_rows, T - t0);
            K::qsa_dec_attn((const float*) qcur + t0 * NH * HD, pools, sel + t0 * cap, P.steps + t0 * K::kStepCount, cap, S, ascratch, attnu + t0 * NH * HD, nb, cs,
                            (const float*) Qf + t0 * NH * 2 * HD, attn32 + t0 * NH * HD, nullptr, nullptr);
        }
    }
    pmark(P, "qsa out");
    if (slow) PF::to_f16(attn32, attn_h, T * NH * HD, cs);
    q8(P, attn_h, T, NH * HD, {{L.wo, N, P.bo, 0}}, PF::q8::Epilogue::StoreBF16, {L.t_o});
}

// The routed experts on Basalt's fused int8 v2 kernels (moe_fused_iq.cu, MIT; Q5_K added for FLE): the layer's rows to int8 once per token, the
// grouping on the GPU (no host sync), gate / up / SwiGLU / H as int8 in one kernel straight from FLE's GGUF blocks, down into the per-slot rows the
// combine reads.  Same bits of the model, summed in another order than MMQ (rel RMS ~4e-4 against it, the same error against FP64; Basalt's
// prefill_fused_iq_test with the A3B Q4_K / Q5_K pairs).  Default on (21.12.2026: KLD -0.000011 +- 0.000095 against MMQ, the chain -7 %, A-B-B-A +3.8 / +17.6 %
// on a busy Titan); FLE_BASALT_PROMPT_FUSED=0: MMQ, 2: Basalt's batches of 128 experts.  A layer takes it when gate and
// up share a format, the kernels cover the pair at 2048 x 512 and every row is 16-byte aligned (Q5_K), else MMQ.
bool moe_fused_ok(const Layer& L) {
    static const int on = std::getenv("FLE_BASALT_PROMPT_FUSED") != nullptr ? std::atoi(std::getenv("FLE_BASALT_PROMPT_FUSED")) : 1;
    if (on == 0) return false;
    const Experts& E = L.experts;
    if (E.stage || E.gate == nullptr || E.up == nullptr || E.down == nullptr || E.gu_type != E.up_type || E.g_stride != E.u_stride) return false;
    if (E.g_stride % FF != 0 || E.d_stride % N != 0) return false;
    const uint64_t gr = E.g_stride / FF, dr = E.d_stride / N;
    const bool al = ((uintptr_t) E.gate & 15u) == 0 && ((uintptr_t) E.up & 15u) == 0 && ((uintptr_t) E.down & 15u) == 0 && E.g_stride % 16 == 0 &&
                    E.d_stride % 16 == 0 && gr % 16 == 0 && dr % 16 == 0;
    return al && PF::fused::native_supported(E.gu_type, E.d_type, -1, N, FF) && PF::fused::native_v2_covers(E.gu_type, E.d_type, -1, N, FF);
}

void moe_fused(Prompt& P, const Layer& L, int64_t T, Carve& cv, float* logits, int32_t* ids, float* w, float* sg, uint16_t* sgate, uint16_t* sup,
               uint16_t* shared) {
    namespace FU = PF::fused;
    const Carve cv0 = cv;   // NVFP4 experts carve their own buffers from here
    cudaStream_t cs = P.cs;
    const int64_t R = T * KT;
    const Experts& E = L.experts;
    void* xa = cv.take<uint8_t>(FU::act_bytes(T, N));
    void* gscr = cv.take<uint8_t>(FU::group_bytes(R, NE));
    int32_t* slot = cv.take<int32_t>((size_t) R);
    int32_t* srcr = cv.take<int32_t>((size_t) R);
    void* ha = cv.take<uint8_t>(FU::act_bytes(R, FF));
    const int comb_vec = moe_comb_vec();
    const bool comb = comb_vec != 0, d16 = moe_d16();
    float* Dm = comb ? nullptr : (float*) cv.take<uint16_t>((size_t) R * N * (d16 ? 1 : 2));   // d16: BF16 rows
    float* accr = comb ? cv.take<float>((size_t) T * N) : nullptr;
    float* wrow = comb ? cv.take<float>((size_t) R) : nullptr;
    pmark(P, "moe router");
    {
        const PF::Gemm::BF16Seg segs[2] = {{L.router, logits, NE, 0}, {L.shexp_gate, sg, 1, 1}};
        P.gemm.bf16_multi(P.mixed_bf, segs, 2, T, N);
    }
    PF::route(logits, ids, w, T, NE, KT, cs, true);
    ptap(P, L.il, "router", logits, NE, NE, kTapF32);
    ptap(P, L.il, "ids", ids, KT, KT, kTapI32);
    ptap(P, L.il, "wts", w, KT, KT, kTapF32);
    pmark(P, "moe shared");
    q8(P, P.mixed_h, T, N, {{L.shexp.gate_data, SFF, sgate, 0}, {L.shexp.up_data, SFF, sup, 0}}, PF::q8::Epilogue::StoreBF16, {L.shexp.gate_type, L.shexp.up_type});
    static const bool swiglu8 = env_on("FLE_BASALT_PROMPT_SWIGLU8");
    const void* down8 = L.shexp.down_type == K::kNativeI8Row ? L.shexp.down_data : P.W->i8_plane(L.shexp.down_data);
    if (swiglu8 && down8 != nullptr) {
        PF::swiglu_pair_i8(sgate, sup, P.gemm.i8_plane(), T, cs, SFF);
        const PF::Gemm::I8Out o{down8, (const uint8_t*) down8 + (size_t) N * SFF, N, shared, 0};
        P.gemm.i8_multi(nullptr, 1, T, SFF, &o, 1, PF::i8::Epilogue::StoreBF16);
    } else {
        PF::swiglu_pair_f16(sgate, sup, sgate, T, SFF, cs);
        q8(P, sgate, T, SFF, {{L.shexp.down_data, N, shared, 0}}, PF::q8::Epilogue::StoreBF16, {L.shexp.down_type});
    }
    ptap(P, L.il, "shared", shared, N, N, kTapBF16);
    if (P.fp4[L.il]) {
        moe_nvfp4(P, L, T, cv0, ids, w, sg, shared);
        return;
    }
    pmark(P, "moe fused");
    FU::quantize_act_native(P.mixed, T, N, xa, cs);
    FU::group(ids, R, KT, NE, gscr, slot, srcr, cs);
    FU::NativeGeom g;
    g.gu_type = E.gu_type;
    g.up_type = E.up_type;
    g.d_type = E.d_type;
    g.gu_row = E.g_stride / FF;
    g.up_row = g.gu_row;
    g.d_row = E.d_stride / N;
    g.up_off = (int64_t) ((intptr_t) E.up - (intptr_t) E.gate);
    g.down_off = 0;
    g.n_embd = N;
    g.n_ff = FF;
    if (comb) {
        PF::moe_wrow(slot, w, wrow, R, cs);
        CK(cudaMemsetAsync(accr, 0, (size_t) T * N * 4, cs));
        g.acc = accr;
        g.wrow = wrow;
        g.vec = comb_vec == 4 ? 4 : comb_vec == 2 ? 2 : 1;
    }
    g.d16 = d16;
    pmark(P, "moe fused experts");
    // every expert in one launch per product: FLE's experts sit at a base and a stride (FLE_BASALT_PROMPT_FUSED=2: Basalt's batches of 128)
    static const int fused_mode = std::getenv("FLE_BASALT_PROMPT_FUSED") != nullptr ? std::atoi(std::getenv("FLE_BASALT_PROMPT_FUSED")) : 1;
    if (fused_mode != 2) {
        static FU::Batch b;   // 2 KB of pointer slots, unused in this form
        b.e0 = 0;
        b.e1 = NE;
        b.gbase = E.gate;
        b.dbase = E.down;
        b.gstride = E.g_stride;
        b.dstride = E.d_stride;
        FU::experts_native(b, g, NE, R, gscr, xa, srcr, ha, Dm, cs);
    } else {
        for (int e0 = 0; e0 < NE; e0 += FU::kMaxBatch) {
            FU::Batch b;
            b.e0 = e0;
            b.e1 = std::min(NE, e0 + FU::kMaxBatch);
            for (int e = b.e0; e < b.e1; ++e) {
                b.blob[e - b.e0] = E.gate + (size_t) e * E.g_stride;
                b.dblob[e - b.e0] = E.down + (size_t) e * E.d_stride;
            }
            FU::experts_native(b, g, NE, R, gscr, xa, srcr, ha, Dm, cs);
        }
    }
    pmark(P, "moe combine");
    // measurement only (FLE_BASALT_PROMPT_WEG bit 2 = 4): the combine left out (wrong outputs), the upper bound of a combine inside the down kernel
    static const bool weg_comb = std::getenv("FLE_BASALT_PROMPT_WEG") != nullptr && (std::atoi(std::getenv("FLE_BASALT_PROMPT_WEG")) & 4) != 0;
    if (d16) P.comb = PF::HcCombine{reinterpret_cast<const uint16_t*>(Dm), slot, w, shared, sg, (int) KT};
    else if (comb) PF::moe_combine_acc(accr, shared, sg, P.bo, T, cs);
    else if (!weg_comb) PF::moe_combine(Dm, slot, w, shared, sg, P.bo, T, KT, cs);
}

// the experts of one layer that have a slot in FLE's MoE cache, from the banks to their places in the ring slot
constexpr unsigned kGatherBytes = 16384;   // one block of 256 threads, four uint4 each
__global__ void x_gather_kernel(const int32_t* __restrict__ res, const uint8_t* bg, const uint8_t* bu, const uint8_t* bd, uint8_t* dg, uint8_t* du, uint8_t* dd, unsigned long long sg,
                                unsigned long long su, unsigned long long sd) {
    const unsigned long long per = (sg + su + sd + kGatherBytes - 1) / kGatherBytes;
    const unsigned e = (unsigned) (blockIdx.x / per);
    const int32_t s = res[e];
    if (s < 0) return;
    const unsigned long long tot = sg + su + sd, at0 = (blockIdx.x - e * per) * (unsigned long long) kGatherBytes;
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned long long at = at0 + (threadIdx.x + 256ull * j) * 16;
        if (at >= tot) return;
        const uint8_t* src;
        uint8_t* to;
        if (at < sg) {
            src = bg + s * sg + at;
            to = dg + e * sg + at;
        } else if (at < sg + su) {
            src = bu + s * su + (at - sg);
            to = du + e * su + (at - sg);
        } else {
            src = bd + s * sd + (at - sg - su);
            to = dd + e * sd + (at - sg - su);
        }
        *(uint4*) to = *(const uint4*) src;
    }
}

// the collected host copies onto the copy stream: one batch call where the toolkit has it, else (or when it is refused) one call each
void x_flush(Prompt& P) {
    const size_t n = P.x_dst.size();
    P.x_copies += n;
#if CUDART_VERSION >= 13030   // cudaMemcpyBatchAsync in the form of CUDA 13.3 (no failIdx)
    if (P.x_batch && n > 3) {
        cudaMemcpyAttributes at{};
        at.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        at.flags = cudaMemcpyFlagPreferOverlapWithCompute;
        size_t first = 0;
        const cudaError_t er = cudaMemcpyBatchAsync(P.x_dst.data(), P.x_src.data(), P.x_len.data(), n, &at, &first, 1, P.x_cs);
        if (er == cudaSuccess) {
            ++P.x_calls;
            return;
        }
        std::fprintf(stderr, "fle-basalt prompt: cudaMemcpyBatchAsync refused (%s): one copy call per run of experts\n", cudaGetErrorString(er));
        cudaGetLastError();
        P.x_batch = false;
    }
#endif
    for (size_t i = 0; i < n; ++i) CK(cudaMemcpyAsync(P.x_dst[i], P.x_src[i], P.x_len[i], cudaMemcpyHostToDevice, P.x_cs));
    P.x_calls += n;
}

// FLE_BASALT_PROMPT_BANKS=3 (check only): the ring's ORDER, which x_verify hides behind its host wait.  A slot is poisoned before it is filled and its `ready` event comes
// late (x_delay); the chain sums every expert on its own stream right after its wait for `ready` and again after the layer (x_sum), and the sums are compared with the host
// experts at the end of the chunk: a missing wait on either side shows as a wrong sum.
void CUDART_CB x_delay(void*) { std::this_thread::sleep_for(std::chrono::milliseconds(3)); }
__global__ void x_sum_kernel(const unsigned long long* __restrict__ p, unsigned long long words, unsigned long long* __restrict__ out) {
    const unsigned e = blockIdx.y;
    unsigned long long s = 0;
    for (unsigned long long i = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (unsigned long long) gridDim.x * blockDim.x)
        s += p[e * words + i] * (2 * i + 1);
    atomicAdd(out + e, s);
}
void x_sum(Prompt& P, const Prompt::XSlot& x, int after) {
    const Experts& E = P.W->layers[(size_t) P.x_il[(size_t) x.ord]].experts;
    const size_t st[3] = {(size_t) E.g_stride, (size_t) E.u_stride, (size_t) E.d_stride};
    unsigned long long* out = P.x_sums + ((size_t) x.ord * 2 + after) * 3 * NE;
    CK(cudaMemsetAsync(out, 0, 3 * NE * 8, P.cs));
    for (int k = 0; k < 3; ++k) {
        x_sum_kernel<<<dim3(8, NE), 256, 0, P.cs>>>((const unsigned long long*) x_teil(x, k, E), st[k] / 8, out + k * NE);
        CK(cudaGetLastError());
    }
}
void x_order_compare(Prompt& P) {
    std::vector<unsigned long long> got(P.x_il.size() * 2 * 3 * NE);
    CK(cudaStreamSynchronize(P.cs));
    CK(cudaMemcpy(got.data(), P.x_sums, got.size() * 8, cudaMemcpyDeviceToHost));
    for (size_t ord = 0; ord < P.x_il.size(); ++ord) {
        const Experts& E = P.W->layers[(size_t) P.x_il[ord]].experts;
        const size_t words[3] = {(size_t) E.g_stride / 8, (size_t) E.u_stride / 8, (size_t) E.d_stride / 8};
        const uint8_t* host[3] = {E.hg, E.hu, E.hd};
        std::vector<unsigned long long>& ref = P.x_ref[ord];
        for (int k = 0; k < 3 && ref.size() < 3 * NE; ++k) {
            for (int e = 0; e < NE; ++e) {
                const unsigned long long* w = (const unsigned long long*) host[k] + e * words[k];
                unsigned long long s = 0;
                for (size_t i = 0; i < words[k]; ++i) s += w[i] * (2 * (unsigned long long) i + 1);
                ref.push_back(s);
            }
        }
        for (int i = 0; i < 2 * 3 * NE; ++i) {
            const int j = i % (3 * NE);
            ++P.x_checked;
            if (got[ord * 2 * 3 * NE + (size_t) i] != ref[(size_t) j] && ++P.x_bad <= 20)
                std::fprintf(stderr, "fle-basalt prompt check: layer %d expert %d part %d wrong %s its use (ring order)\n", P.x_il[ord], j % NE, j / NE, i < 3 * NE ? "before" : "after");
        }
    }
}

// the experts of entry `ord` the slot still lacks: from host memory (runs of neighbours in one copy), and with `banks` those of the MoE cache from the card.
// all: also the cached ones cross the bus (x_banks off).  Host copies are safe at any time; the banks are read only inside a prompt_run.
// (A cached expert between two runs is not copied along to join them: its bytes take longer on the bus than the calls it saves.)
void x_fill(Prompt& P, Prompt::XSlot& x, bool banks) {
    const double t0 = host_ms();
    const int il = P.x_il[(size_t) x.ord];
    const Experts& E = P.W->layers[(size_t) il].experts;
    const size_t sg = (size_t) E.g_stride, su = (size_t) E.u_stride, sd = (size_t) E.d_stride;
    const int32_t* res = P.x_banks ? P.x_res.data() + (size_t) il * NE : nullptr;
    uint8_t *const tg = x_teil(x, 0, E), *const tu = x_teil(x, 1, E), *const td = x_teil(x, 2, E);
    int cached = 0;
    P.x_dst.clear();
    P.x_src.clear();
    P.x_len.clear();
    auto copy = [&](uint8_t* dst, const uint8_t* src, size_t n) {
        P.x_dst.push_back(dst);
        P.x_src.push_back((void*) src);
        P.x_len.push_back(n);
    };
    for (int e = 0; e < NE;) {
        if (res != nullptr && res[e] >= 0) { cached += x.have[e] ? 0 : 1; ++e; continue; }
        if (x.have[e]) { ++e; continue; }
        int e1 = e;
        while (e1 < NE && !x.have[e1] && (res == nullptr || res[e1] < 0)) x.have[e1++] = true;
        const size_t n = (size_t) (e1 - e);
        copy(tg + e * sg, E.hg + e * sg, n * sg);
        copy(tu + e * su, E.hu + e * su, n * su);
        copy(td + e * sd, E.hd + e * sd, n * sd);
        P.x_bytes += n * (sg + su + sd);
        e = e1;
    }
    x_flush(P);
    if (banks && cached > 0 && !(P.x_direkt && !P.fused[il])) {   // (else the products read them in the banks)
        const unsigned blocks = (unsigned) (NE * ((sg + su + sd + kGatherBytes - 1) / kGatherBytes));
        x_gather_kernel<<<blocks, 256, 0, P.x_cs>>>((P.x_res_dev != nullptr ? P.x_res_dev : P.W->stage.res_all) + (size_t) il * NE, E.gate, E.up, E.down, tg, tu, td, sg, su, sd);
        CK(cudaGetLastError());
        for (int e = 0; e < NE; ++e) {   // the kernel writes every cached expert, also one the slot had
            if (res[e] < 0) continue;
            x.bank[e] = true;
            x.have[e] = x.have[e] || P.x_ring;   // the weights never change: it stays valid until the slot gets another layer
            P.x_bank_bytes += sg + su + sd;
        }
    }
    if (P.x_order) CK(cudaLaunchHostFunc(P.x_cs, x_delay, nullptr));
    CK(cudaEventRecord(x.ready, P.x_cs));
    ++P.x_fills;
    P.x_ms += host_ms() - t0;
}

// entry `ord` of x_il into slot x: after the chain's last use of the slot, on the copy stream
void x_fetch(Prompt& P, Prompt::XSlot& x, int ord, bool banks) {
    if (x.used) CK(cudaStreamWaitEvent(P.x_cs, x.done, 0));
    if (P.x_order) CK(cudaMemsetAsync(x.p, 0xA5, P.x_slot_bytes, P.x_cs));
    x.ord = ord;
    std::fill(x.have, x.have + NE, false);
    std::fill(x.bank, x.bank + NE, false);
    x_fill(P, x, banks);
    P.x_next = (ord + 1) % (int) P.x_il.size();
}
// FLE_BASALT_PROMPT_LEIHE: the ring takes its slots.  What they hold is noted (no window runs until prompt_banks_return, so nothing moves meanwhile)
void leihe_nehmen(Prompt& P) {
    Prompt::Leihe& l = P.lh;
    if (!l.on || l.weg) return;
    const MoeStage& S = P.W->stage;
    CK(cudaMemcpy(l.own.data(), S.own + l.G->own_off + l.s0, (size_t) l.n * 4, cudaMemcpyDeviceToHost));
    for (int32_t k : l.own)
        if (k >= (int32_t) kLayers * NE || (k >= 0 && P.W->layers[(size_t) (k / NE)].experts.grp != l.G->grp)) throw std::runtime_error("prompt: a lent slot names an expert of another group");
    l.weg = true;
    S.ctl->reserved[FLE_BASALT_MOECACHE_LENT] = (uint32_t) l.n;   // FLE asks for them (fle_basalt_banks_return) before its own graph reads the banks
    for (Prompt::XSlot& x : P.xs_) x.ord = -1;
}
// before a chunk: both slots under way (they usually are, from the end of the previous chunk)
void x_begin(Prompt& P) {
    if (P.x_il.empty()) return;
    const int n = (int) P.x_il.size(), n_slots = P.xs_[1].p != nullptr ? 2 : 1;
    leihe_nehmen(P);
    if (P.x_banks) CK(cudaMemcpy(P.x_res.data(), P.W->stage.res_all, P.x_res.size() * 4, cudaMemcpyDeviceToHost));
    if (P.lh.weg) {   // the lent slots' experts are missing; the gather kernel reads the same table (copied in stream order, behind the last chunk's gathers)
        for (int32_t k : P.lh.own)
            if (k >= 0) P.x_res[(size_t) k] = -1;
        const int i = P.x_res_at ^= 1;   // (nothing says that a pageable source is read when the call returns: docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)
        if (P.x_res_ev[i] == nullptr) CK(cudaEventCreateWithFlags(&P.x_res_ev[i], cudaEventDisableTiming));
        else CK(cudaEventSynchronize(P.x_res_ev[i]));
        P.x_res_up[i] = P.x_res;
        CK(cudaMemcpyAsync(P.x_res_dev, P.x_res_up[i].data(), P.x_res_up[i].size() * 4, cudaMemcpyHostToDevice, P.x_cs));
        CK(cudaEventRecord(P.x_res_ev[i], P.x_cs));
    }
    const int o0 = P.xs_[0].ord, o1 = P.xs_[1].ord;
    if (n_slots == 1 ? o0 == 0 : (o0 == 0 && o1 == 1 % n) || (o1 == 0 && o0 == 1 % n)) {
        // on the way since the previous chunk, without the experts the cache held then: those now, and whatever the cache dropped since
        for (int o = 0; o < n_slots && P.x_banks; ++o) {
            Prompt::XSlot& x = P.xs_[o0 == o ? 0 : 1];
            if (x.used) CK(cudaStreamWaitEvent(P.x_cs, x.done, 0));
            x_fill(P, x, true);
        }
        return;
    }
    x_fetch(P, P.xs_[0], 0, true);
    if (n_slots == 2) x_fetch(P, P.xs_[1], 1 % n, true);
}

// FLE_BASALT_PROMPT_BANKS=2 (check only): the slot's bytes against the host experts
void x_verify(Prompt& P, const Prompt::XSlot& x) {
    const int il = P.x_il[(size_t) x.ord];
    const Experts& E = P.W->layers[(size_t) il].experts;
    const size_t st[3] = {(size_t) E.g_stride, (size_t) E.u_stride, (size_t) E.d_stride};
    const uint8_t* host[3] = {E.hg, E.hu, E.hd};
    std::vector<uint8_t> got((st[0] + st[1] + st[2]) * NE);
    CK(cudaStreamSynchronize(P.x_cs));
    size_t off = 0;
    for (int k = 0; k < 3; ++k) {
        CK(cudaMemcpy(got.data() + off, x_teil(x, k, E), st[k] * NE, cudaMemcpyDeviceToHost));
        off += st[k] * NE;
    }
    off = 0;
    for (int k = 0; k < 3; ++k) {
        for (int e = 0; e < NE; ++e) {
            const bool bank = x.bank[e];
            if (k == 0) { ++P.x_checked; P.x_checked_banks += bank ? 1 : 0; }
            if (std::memcmp(got.data() + off + e * st[k], host[k] + e * st[k], st[k]) != 0 && ++P.x_bad <= 20) {
                std::fprintf(stderr, "fle-basalt prompt check: layer %d expert %d part %d differs from host memory (%s)\n", il, e, k, bank ? "from the MoE cache" : "over the bus");
            }
        }
        off += st[k] * NE;
    }
}

void moe_half_on_card(Prompt& P, const Layer& L, int64_t T);
void moe_half(Prompt& P, const Layer& L, int64_t T) {
    if (!L.experts.stage) { moe_half_on_card(P, L, T); return; }
    int ord = 0;
    while (P.x_il[(size_t) ord] != L.il) ++ord;
    Prompt::XSlot* x = P.xs_[0].ord == ord ? &P.xs_[0] : P.xs_[1].ord == ord ? &P.xs_[1] : nullptr;
    if (x == nullptr) { x = &P.xs_[0]; x_fetch(P, *x, ord, true); ++P.x_miss; }
    CK(cudaStreamWaitEvent(P.cs, x->ready, 0));
    if (P.x_check) x_verify(P, *x);
    if (P.x_order) x_sum(P, *x, 0);
    P.x_bank = P.x_direkt && !P.fused[L.il] ? &L.experts : nullptr;
    P.x_bank_res = P.x_res.data() + (size_t) L.il * NE;
    moe_half_on_card(P, on_slot(L, *x), T);
    P.x_bank = nullptr;
    if (P.x_order) x_sum(P, *x, 1);
    CK(cudaEventRecord(x->done, P.cs));
    x->used = true;
    if (P.x_ring && P.x_next == ord) P.x_next = (ord + 1) % (int) P.x_il.size();   // one or two host layers: the slot already holds what comes next into it
    else if (P.x_letzt && P.x_next <= ord) {}   // no chunk follows: nothing to fetch for it (x_begin finds other layers in the ring and starts over)
    else x_fetch(P, *x, P.x_next, P.x_next > ord);   // the first layers again (the next chunk): only what comes from host memory, the banks may change before it runs
}

void moe_half_on_card(Prompt& P, const Layer& L, int64_t T) {
    cudaStream_t cs = P.cs;
    const int64_t R = T * KT;
    Carve cv{P.region, P.region + P.region_bytes};
    float* logits = cv.take<float>((size_t) T * NE);
    int32_t* ids = cv.take<int32_t>((size_t) R);
    float* w = cv.take<float>((size_t) R);
    float* sg = cv.take<float>((size_t) T);
    uint16_t* sgate = cv.take<uint16_t>((size_t) T * SFF);
    uint16_t* sup = cv.take<uint16_t>((size_t) T * SFF);
    uint16_t* shared = cv.take<uint16_t>((size_t) T * N);
    if (P.fused[L.il]) {
        moe_fused(P, L, T, cv, logits, ids, w, sg, sgate, sup, shared);
        return;
    }
    void* Xq = cv.take<uint8_t>(PF::mmq::q8_bytes(R, N));
    const bool geteilt = mmq_geteilt();
    float* GU = geteilt ? nullptr : cv.take<float>((size_t) R * 2 * FF);
    float* H = geteilt ? nullptr : cv.take<float>((size_t) R * FF);
    void* Hq = cv.take<uint8_t>(PF::mmq::q8_bytes(R, FF));
    float* Dm = cv.take<float>((size_t) R * std::max(N, 2 * FF));
    if (geteilt) GU = Dm;   // (every launch below waits for the one before it on the stream)
    pmark(P, "moe router");
    // router and the shared expert's scalar gate in one launch, the route
    {
        const PF::Gemm::BF16Seg segs[2] = {{L.router, logits, NE, 0}, {L.shexp_gate, sg, 1, 1}};
        P.gemm.bf16_multi(P.mixed_bf, segs, 2, T, N);
    }
    PF::route(logits, ids, w, T, NE, KT, cs, true);
    ptap(P, L.il, "router", logits, NE, NE, kTapF32);
    ptap(P, L.il, "ids", ids, KT, KT, kTapI32);
    ptap(P, L.il, "wts", w, KT, KT, kTapF32);
    CK(cudaMemcpyAsync(P.h_ids, ids, (size_t) R * 4, cudaMemcpyDeviceToHost, cs));
    pmark(P, "moe shared");
    // the shared expert (Q8_0: gate / up, SwiGLU as FP16 rows, down) while the ids travel
    q8(P, P.mixed_h, T, N, {{L.shexp.gate_data, SFF, sgate, 0}, {L.shexp.up_data, SFF, sup, 0}}, PF::q8::Epilogue::StoreBF16, {L.shexp.gate_type, L.shexp.up_type});
    PF::swiglu_pair_f16(sgate, sup, sgate, T, SFF, cs);
    q8(P, sgate, T, SFF, {{L.shexp.down_data, N, shared, 0}}, PF::q8::Epilogue::StoreBF16, {L.shexp.down_type});
    ptap(P, L.il, "shared", shared, N, N, kTapBF16);
    pmark(P, "moe host grouping (idle)");
    CK(cudaStreamSynchronize(cs));
    // the (token, k) pairs grouped by expert (ascending id, a token's pairs in token order): slot[i] = sorted row, src[p] = token
    const double tg0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    int32_t cnt[NE] = {}, off[NE + 1] = {};
    for (int64_t i = 0; i < R; ++i) {
        const int32_t e = P.h_ids[i];
        if (e < 0 || e >= NE) throw std::runtime_error("prompt: routed id out of range");
        ++cnt[e];
    }
    int32_t* slot_h = (int32_t*) P.h_pack;
    int32_t* src_h = slot_h + R;
    int32_t* bounds_h = src_h + R;
    const size_t ptr_off = a256((size_t) (2 * R + NE + 1) * 4);
    const void** ptr_h = (const void**) (P.h_pack + ptr_off);
    // the experts with rows, the fullest first (ties: lower id): MMQ's grid covers a product's fullest expert, so groups of similar row counts waste no tiles
    static const int mmq_group = std::getenv("FLE_BASALT_PROMPT_MMQ_GROUP") != nullptr ? std::max(1, std::atoi(std::getenv("FLE_BASALT_PROMPT_MMQ_GROUP"))) : 32;
    static const bool mmq_sort = std::getenv("FLE_BASALT_PROMPT_MMQ_SORT") == nullptr || std::strcmp(std::getenv("FLE_BASALT_PROMPT_MMQ_SORT"), "0") != 0;
    int n = 0;
    int32_t order[NE];
    for (int e = 0; e < NE; ++e)
        if (cnt[e] > 0) order[n++] = e;
    if (mmq_sort) std::stable_sort(order, order + n, [&](int32_t a, int32_t b) { return cnt[a] > cnt[b]; });
    for (int j = 0, r = 0; j < n; ++j) {
        off[order[j]] = r;
        r += cnt[order[j]];
    }
    {
        int32_t fill[NE];
        std::memcpy(fill, off, sizeof(fill));
        for (int64_t i = 0; i < R; ++i) {
            const int32_t p = fill[P.h_ids[i]]++;
            slot_h[i] = p;
            src_h[p] = (int32_t) (i / KT);
        }
    }
    const Experts& E = L.experts;
    for (int j = 0; j < n; ++j) {
        const int e = order[j];
        bounds_h[j] = off[e];
        const int32_t s = P.x_bank != nullptr ? P.x_bank_res[e] : -1;   // FLE_BASALT_PROMPT_LEIHE bit 2: the slot of FLE's cache that holds the expert, read where it is
        const Experts& Q = s >= 0 ? *P.x_bank : E;
        const size_t q = s >= 0 ? (size_t) s : (size_t) e;
        if (s >= 0) P.x_bank_bytes += E.g_stride + E.u_stride + E.d_stride;
        ptr_h[j] = Q.gate + q * E.g_stride;
        ptr_h[NE + j] = Q.up + q * E.u_stride;
        ptr_h[2 * NE + j] = Q.down + q * E.d_stride;
        ptr_h[3 * NE + j] = E.nv_scale != nullptr ? E.nv_scale + (size_t) 4 * e : nullptr;   // NVFP4: {s_gate, s_up, s_down, 0}
    }
    bounds_h[n] = (int32_t) R;
    P.ms_host_group += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - tg0;
    CK(cudaMemcpyAsync(P.d_pack, P.h_pack, ptr_off + (size_t) 4 * NE * 8, cudaMemcpyHostToDevice, cs));
    const int32_t* slot_d = (const int32_t*) P.d_pack;
    const int32_t* src_d = slot_d + R;
    const int32_t* bounds_d = src_d + R;
    const void* const* ptr_d = (const void* const*) (P.d_pack + ptr_off);
    pmark(P, "moe quant x");
    // the layer's rows as q8_1 in expert order, gate and up (two products: FLE keeps them in two tensors), SwiGLU, H as q8_1, down
    // (the products in groups of mmq_group experts: absolute row bounds, the group's slice of the pointer tables, its fullest expert's rows as the grid)
    PF::mmq::quantize(P.mixed, src_d, Xq, E.gu_type, N, N, R, cs);
    pmark(P, "moe mmq gate+up");
    // groups: at most mmq_group experts, and (FLE_BASALT_PROMPT_MMQ_FRAC > 0) a new group as soon as an expert has fewer rows than that share of the group's first
    static const double mmq_frac = std::getenv("FLE_BASALT_PROMPT_MMQ_FRAC") != nullptr ? std::atof(std::getenv("FLE_BASALT_PROMPT_MMQ_FRAC")) : 0.0;
    int gstart[NE + 1], ngroups = 0;
    for (int j = 0; j < n;) {
        const int j0 = j;
        gstart[ngroups++] = j0;
        ++j;
        while (j < n && j - j0 < mmq_group && (mmq_frac <= 0.0 || (double) cnt[order[j]] >= mmq_frac * (double) cnt[order[j0]])) ++j;
    }
    gstart[ngroups] = n;
    // measurement only (FLE_BASALT_PROMPT_WEG bit 1 = 2): the expert products left out (wrong outputs), the upper bound of a faster expert GEMM
    static const bool weg_mmq = std::getenv("FLE_BASALT_PROMPT_WEG") != nullptr && (std::atoi(std::getenv("FLE_BASALT_PROMPT_WEG")) & 2) != 0;
    if (weg_mmq) ngroups = 0;
    for (int g = 0; g < ngroups; ++g) {
        const int j0 = gstart[g], ng = gstart[g + 1] - j0;
        int maxr = 0;
        for (int j = j0; j < j0 + ng; ++j) maxr = std::max(maxr, cnt[order[j]]);
        PF::mmq::Product gu;
        gu.w = E.gate; gu.type = E.gu_type; gu.w_rows = FF; gu.w_cols = N; gu.expert_bytes = E.g_stride; gu.n = ng; gu.xq = Xq; gu.bounds = bounds_d + j0; gu.ids = P.ident;
        gu.total_rows = R; gu.max_rows = maxr; gu.dst = GU; gu.ld_dst = 2 * FF; gu.w_ptrs = ptr_d + j0;
        P.mmq->run(gu, cs);
        gu.w = E.up; gu.type = E.up_type; gu.expert_bytes = E.u_stride; gu.dst = GU + FF; gu.w_ptrs = ptr_d + NE + j0;
        P.mmq->run(gu, cs);
    }
    pmark(P, "moe swiglu+quant");
    // SwiGLU and H's q8_1 rows in one kernel (Basalt's swiglu_clamped_quantize, unclamped: H never reaches memory); FLE_BASALT_PROMPT_SWQ=0: two kernels
    const bool swq = mmq_swq();
    if (swq || E.nv_scale != nullptr) {   // (the products leave NVFP4's matrix scales out: h = silu(s_gate g) (s_up u) s_down here)
        PF::mmq::ClampedTails nv;
        nv.ptrs = (const uint8_t* const*) (ptr_d + 3 * NE);
        nv.bounds = bounds_d;
        nv.n = n;
        PF::mmq::swiglu_clamped_quantize(GU, nullptr, Hq, E.d_type, R, FF, INFINITY, cs, E.nv_scale != nullptr ? &nv : nullptr);
    } else {
        PF::mmq::swiglu(GU, H, R, FF, false, cs);
        PF::mmq::quantize(H, nullptr, Hq, E.d_type, FF, FF, R, cs);
    }
    pmark(P, "moe mmq down");
    for (int g = 0; g < ngroups; ++g) {
        const int j0 = gstart[g], ng = gstart[g + 1] - j0;
        int maxr = 0;
        for (int j = j0; j < j0 + ng; ++j) maxr = std::max(maxr, cnt[order[j]]);
        PF::mmq::Product dn;
        dn.w = E.down; dn.type = E.d_type; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = E.d_stride; dn.n = ng; dn.xq = Hq; dn.bounds = bounds_d + j0; dn.ids = P.ident;
        dn.total_rows = R; dn.max_rows = maxr; dn.dst = Dm; dn.ld_dst = N; dn.w_ptrs = ptr_d + 2 * NE + j0;
        P.mmq->run(dn, cs);
    }
    pmark(P, "moe combine");
    PF::moe_combine(Dm, slot_d, w, shared, sg, P.bo, T, KT, cs);
}

void ple_block(Prompt& P, const Weights& W, const PromptIo& io, int64_t T) {
    cudaStream_t cs = P.cs;
    pmark(P, "ple");
    if (P.Rf != nullptr) PF::r_widen(P.Rb, T * D, cs);
    SaveCuts cuts(P, T);
    for (int64_t t0 = 0, n = 0; t0 < T; t0 += n) {   // (the history advances with every batch as with every token)
        int k_save = -1;
        n = cuts.end(t0, P.ple_rows, k_save) - t0;
        Carve cv{P.region, P.region + P.region_bytes};
        float* key = cv.take<float>((size_t) n * D);
        float* qn = cv.take<float>((size_t) n * D);
        float* val = cv.take<float>((size_t) n * N);
        float* gate = cv.take<float>((size_t) n * 4);
        uint16_t* e16 = cv.take<uint16_t>((size_t) n * N);
        float* Rn = P.Rf != nullptr ? P.Rf + t0 * D : cv.take<float>((size_t) n * D);   // the batch's residual rows
        if (P.Rf == nullptr) widen_rows(P.Rb + t0 * D, Rn, n, cs);
        if (P.emb_b16) e16 = (uint16_t*) P.ple_emb + t0 * N;   // (they came as BF16 rows)
        else PF::to_bf16(P.ple_emb + t0 * N, e16, n * N, cs);
        P.gemm.bf16(e16, W.ple1.key_bf16, key, n, D, N);
        P.gemm.bf16(e16, W.ple1.value_bf16, val, n, N, N);
        K::native_ple_postops_batch(key, Rn, val, io.ple_hist, W.ple1, qn, gate, (int) n, cs);
        if (P.Rf == nullptr) PF::to_bf16(Rn, P.Rb + t0 * D, n * D, cs);
        if (k_save >= 0) save_state(P, io.ple_hist, -1, k_save);
    }
    if (P.Rf != nullptr) PF::r_narrow(P.Rb, T * D, cs);
}

// the head over the chunk's rows t >= n_skip (teacher-forced evaluation): output_hc read / down / SiLU / up mix over the BF16 rows, output.weight (Q8_0) on the
// int8 tensor cores; the logits rows go to dst (VOCAB floats apart)
void head_rows(Prompt& P, int64_t T, int n_skip, float* dst) {
    const Weights& W = *P.W;
    cudaStream_t cs = P.cs;
    const HcHalf& H = W.head.hc;
    PF::hc_read(P.Rb, nullptr, P.inj, H.norm, P.inj16[0][0], EPS, P.grs, P.xn16, nullptr, nullptr, T, cs);   // no inject rows: a dummy (inj unused)
    P.gemm.bf16_w(P.xn16, (const uint16_t*) H.down.key, P.lo, T, LR, D);
    PF::gr_silu(P.lo, P.lo16, T, cs);
    if (H.up.rows != D || H.up.cols != LR || H.up.q == nullptr) throw std::runtime_error("prompt: output_hc up copy is not [8192][256]");
    hc8g_bf16_kernel<<<(unsigned) (((int64_t) D * LR + 255) / 256), 256, 0, cs>>>(H.up.q, H.up.s, LR, H.up.srow, H.up.g, (int64_t) D * LR, P.up16);
    CK(cudaGetLastError());
    if (!(T >= PF::kUpMixMinT && PF::gr_up_mix(P.lo16, P.up16, (const uint16_t*) P.Rb, P.grs, H.norm, nullptr, P.mixed_bf, T, cs, P.mixed_h))) {
        P.gemm.bf16(P.lo16, P.up16, P.gated, T, D, LR);
        PF::gr_mix_r((const uint16_t*) P.Rb, P.grs, H.norm, P.gated, nullptr, P.mixed_bf, T, cs, P.mixed_h);
    }
    const int64_t n = T - n_skip;
    if (n > 0) q8(P, P.mixed_h + (size_t) n_skip * N, n, N, {{W.head.w, (int64_t) W.head.n_vocab, dst, (int64_t) W.head.n_vocab}}, PF::q8::Epilogue::Store, {W.head.t_out});
}

// the step / position rows of T rows at pos0 and the skip word, uploaded on P.cs from pinned staging (written again once the previous copies are done)
void rows_fill(Prompt& P, const K::QsaShapes& S, int64_t pos0, int64_t T, int n_skip) {
    CK(cudaEventSynchronize(P.up_ev));   // (returns at once before the first record)
    for (int64_t t = 0; t < T; ++t) {
        K::qsa_step_fill(P.h_steps + t * K::kStepCount, pos0 + t, S);
        for (int h = 0; h < NH; ++h) P.h_pos[(size_t) t * NH + h] = (int32_t) (pos0 + t);
        for (int h = 0; h < NKV; ++h) P.h_pos[(size_t) T * NH + (size_t) t * NKV + h] = (int32_t) (pos0 + t);
        for (int h = 0; h < IQ; ++h) P.h_pos[(size_t) T * (NH + NKV) + (size_t) t * IQ + h] = (int32_t) (pos0 + t);
    }
    P.h_skip[0] = n_skip;   // (words 1..3 stay 0)
    CK(cudaMemcpyAsync(P.steps, P.h_steps, (size_t) T * K::kStepCount * 4, cudaMemcpyHostToDevice, P.cs));
    CK(cudaMemcpyAsync(P.posb, P.h_pos, (size_t) T * (NH + NKV + IQ) * 4, cudaMemcpyHostToDevice, P.cs));
    CK(cudaMemcpyAsync(P.d_skip, P.h_skip, 16, cudaMemcpyHostToDevice, P.cs));
    CK(cudaEventRecord(P.up_ev, P.cs));
}

// the PLE rows of a chunk: on the side stream (behind the chain's last read of the previous ones; the chain waits for ple_up before it reads them), or on the chain's own
void ple_upload(Prompt& P, const char* ple_host, int64_t T) {
    cudaStream_t st = P.async ? P.up_cs : P.cs;
    if (P.async) CK(cudaStreamWaitEvent(st, P.ple_done, 0));
    CK(cudaMemcpyAsync(P.ple_emb, ple_host, (size_t) T * N * (P.emb_b16 ? 2 : 4), cudaMemcpyHostToDevice, st));
    if (P.async) CK(cudaEventRecord(P.ple_up, st));
}

// one chunk of T rows at pos0 (n_skip: the first rows' cells stay FLE's)
void run_chunk(Prompt& P, const PromptIo& io, int64_t pos0, int64_t T, int n_skip, const char* emb_host, const char* ple_host, uint64_t emb_id, float* logits_rows) {
    const Weights& W = *P.W;
    cudaStream_t cs = P.cs;
    const K::QsaShapes& S = io.S;
    P.comb = PF::HcCombine{};   // (a chunk that failed half way may have left them set)
    P.hc_ready = false;
    x_begin(P);
    rows_fill(P, S, pos0, T, n_skip);
    if (P.next_id != 0 && P.next_id == emb_id && P.next_src == emb_host && P.next_n >= T && P.next_b16 == P.emb_b16) {   // up since the last call: in the other buffer
        std::swap(P.emb, P.ple_emb);
        CK(cudaStreamWaitEvent(cs, P.next_up, 0));
        ++P.n_next_hit;
    } else {
        CK(cudaMemcpyAsync(P.emb, emb_host, (size_t) T * N * (P.emb_b16 ? 2 : 4), cudaMemcpyHostToDevice, cs));
    }
    P.next_id = 0;
    P.emb_id = emb_id;
    P.emb_src = emb_host;
    P.emb_n = T;
    if (!P.rows_async) CK(cudaStreamSynchronize(cs));   // pageable host rows
    const bool ple_now = P.rows_async && P.ple_ready == nullptr;   // complete already: they travel beside layer 0
    if (ple_now) ple_upload(P, ple_host, T);
    pmark(P, "inputs");
    if (P.emb_b16) broadcast16((const uint16_t*) P.emb, P.Rb, T, cs);
    else PF::gr_broadcast(P.emb, P.Rb, T, cs);
    ptap(P, -1, "R0", P.Rb, D, D, kTapBF16);
    bool normed = false;
    for (int il = 0; il < NL; ++il) {
        const Layer& L = W.layers[(size_t) il];
        if (il == 1) {
            // the PLE rows only now: the caller may still be gathering them (ple_ready) while layer 0 runs
            if (P.ple_ready != nullptr) {
                const int pr = P.ple_ready(P.ple_user);
                P.ple_ready = nullptr;
                if (pr != 0) throw std::runtime_error("prompt: the caller's PLE rows are not available");
            }
            if (!ple_now) ple_upload(P, ple_host, T);   // (layer 0 is launched and runs on)
            if (P.async) CK(cudaStreamWaitEvent(cs, P.ple_up, 0));
            ple_block(P, W, io, T);
            if (P.async) CK(cudaEventRecord(P.ple_done, cs));
        }
        for (int half = 0; half < 2; ++half) {
            const HcHalf& H = half == 0 ? L.attn : L.ffn;
            hc_half(P, H, P.inj16[il][half], T, normed, half == 1 && P.mixed != nullptr && (!P.fp4[il] || g_ptap.on), P.fp8 ? &P.hcf[il][half] : nullptr);
            normed = false;
            if (half == 0) ptap(P, il, "mixed", P.mixed_h, N, N, kTapF16);
            else ptap(P, il, "mixed2", P.mixed, N, N, kTapF32);
            if (half == 1) moe_half(P, L, T);
            else if (L.qsa) qsa_half(P, L, io, il, pos0, T, n_skip);
            else gdn_half(P, L, io, il, T);
            if (half == 0) ptap(P, il, "bo", P.bo, N, N, kTapBF16);
            // the write of this half, fused with the next half's read (not before the PLE block of layer 1, not after the last layer)
            const int nl = half == 0 ? il : il + 1;
            const bool fuse = nl < NL && !(half == 1 && nl == 1);
            pmark(P, "hc write");
            if (fuse) {
                const Layer& Ln = W.layers[(size_t) nl];
                const HcHalf& Hn = half == 0 ? Ln.ffn : Ln.attn;
                const PF::HcCombine* cbp = P.comb.any() ? &P.comb : nullptr;
                if (P.fp8 && P.hc_rows > 0) {   // and its down product and up mix, slice by slice (want_f32 as the next hc_half call has it)
                    const int hn = 1 - half;
                    hc_slices(P, Hn, P.inj16[nl][hn], T, P.bo, cbp, hn == 1 && P.mixed != nullptr && (!P.fp4[nl] || g_ptap.on), P.hcf[nl][hn]);
                    P.hc_ready = true;
                } else if (P.fp8) PF::hc_read_f8(P.Rb, P.bo, P.inj, Hn.norm, P.inj16[nl][half == 0 ? 1 : 0], EPS, P.grs, P.xq8, P.xs, T, cs, cbp, false, (hc_walk() & 1) != 0);
                else PF::hc_read(P.Rb, P.bo, P.inj, Hn.norm, P.inj16[nl][half == 0 ? 1 : 0], EPS, P.grs, P.xn16, nullptr, nullptr, T, cs, cbp);
                normed = true;
            } else {
                if ((hc_walk() & 4) != 0) PF::gr_write_rows(P.Rb, P.bo, P.inj, T, cs, P.comb.any() ? &P.comb : nullptr);
                else {
                    if (P.comb.D8 != nullptr) PF::moe_combine8(P.comb, P.bo, T, cs);
                    else if (P.comb.Dm != nullptr) PF::moe_combine16(P.comb.Dm, P.comb.slot, P.comb.w, P.comb.shared, P.comb.sg, P.bo, T, P.comb.k, cs);
                    PF::gr_write(P.Rb, P.bo, P.inj, T, cs);
                }
            }
            P.comb = PF::HcCombine{};
        }
    }
    pmark(P, "head / widen");
    if (logits_rows != nullptr) head_rows(P, T, n_skip, logits_rows);
    if (P.Rf != nullptr) PF::r_widen(P.Rb, T * D, cs);   // R as FP32 rows: the h rows and the head read them (else widened there)
    pmark(P, "end");
    pflush(P, T);
    if (P.x_order) x_order_compare(P);
}

// the last chunk of a call is launched: the next call's embedding rows, behind layer 1 (the last to read ple_emb).  Before the h rows: the host waits for the chain there
void next_rows(Prompt& P, const PromptOut& out, size_t row_b) {
    if (out.next_embd == nullptr || !P.async) return;
    int32_t n = 0;
    uint64_t id = 0;
    const void* p = out.next_embd(out.next_user, &n, &id);
    n = (int32_t) std::min<int64_t>(n, (int64_t) (P.emb_cap / row_b));
    if (p == nullptr || n <= 0 || id == 0) return;
    CK(cudaStreamWaitEvent(P.up_cs, P.ple_done, 0));
    CK(cudaMemcpyAsync(P.ple_emb, p, (size_t) n * row_b, cudaMemcpyHostToDevice, P.up_cs));
    CK(cudaEventRecord(P.next_up, P.up_cs));
    P.next_id = id; P.next_src = (const char*) p; P.next_n = n; P.next_b16 = P.emb_b16;
    P.next_open = true;
    ++P.n_next;
}

}  // namespace

const float* prompt_run(Prompt& P, const PromptIo& io, int64_t pos, int64_t T, int n_skip, const void* emb_host, const void* ple_host, const PromptOut& out) {
    CK(cudaSetDevice(P.gpu));
    P.ple_ready = out.ple_ready;
    P.ple_user = out.ple_user;
    P.rows_async = P.async && out.rows_pinned;
    save_begin(P, out);
    if (!g_ptap.init) {
        g_ptap.init = true;
        const char* tp = std::getenv("FLE_BASALT_PROMPT_TAP");
        if (tp != nullptr && *tp != 0) {
            g_ptap.f = std::fopen(tp, "wb");
            g_ptap.on = g_ptap.f != nullptr;
            if (std::getenv("FLE_BASALT_PROMPT_TAP_ROW") != nullptr) g_ptap.row = std::atoi(std::getenv("FLE_BASALT_PROMPT_TAP_ROW"));
        }
    }
    int64_t done = 0;
    const float* last = nullptr;
    P.emb_b16 = out.rows_bf16;
    const size_t row_b = (size_t) N * (out.rows_bf16 ? 2 : 4);
    while (done < T) {
        const int64_t Tc = std::min<int64_t>(std::min<int64_t>(P.Tmax, (int64_t) (P.emb_cap / row_b)), T - done);
        const int skip = done == 0 ? n_skip : 0;
        P.sv_off = done;
        float* lg = out.logits_all != nullptr ? out.logits_all + (size_t) std::max<int64_t>(0, done - n_skip) * (size_t) P.W->head.n_vocab : nullptr;
        P.x_letzt = P.lh.on && done + Tc == T && out.next_embd == nullptr;
        run_chunk(P, io, pos + done, Tc, skip, (const char*) emb_host + done * row_b, (const char*) ple_host + done * row_b, out.emb_id, lg);
        g_ptap.on = false;   // only the first chunk
        if (done + Tc == T) next_rows(P, out, row_b);
        // the h rows of this chunk's output rows (rows >= n_skip of the ubatch)
        const int64_t o0 = std::max<int64_t>(done, n_skip);   // first output row of the chunk (ubatch index)
        const int64_t no = done + Tc - o0;
        for (int d = 0; d < 2 && no > 0; ++d) {
            if (out.h_dev[d] == nullptr) continue;
            for (int64_t j = 0; j < no; ++j) P.h_hidx[j] = out.h_idx[d] ? out.h_idx[d][o0 - n_skip + j] : (int32_t) (o0 - n_skip + j);
            CK(cudaMemcpyAsync(P.d_hidx, P.h_hidx, (size_t) no * 4, cudaMemcpyHostToDevice, P.cs));
            if (P.Rf != nullptr) scatter_rows_kernel<<<dim3(8, (unsigned) no), 256, 0, P.cs>>>(P.Rf + (o0 - done) * D, P.d_hidx, (char*) out.h_dev[d], out.h_ld[d], (int) no);
            else scatter_rows16_kernel<<<dim3(4, (unsigned) no), 256, 0, P.cs>>>(P.Rb + (o0 - done) * D, P.d_hidx, (char*) out.h_dev[d], out.h_ld[d], (int) no);
            CK(cudaGetLastError());
            CK(cudaStreamSynchronize(P.cs));   // the pinned index staging is reused by the next destination
        }
        if (P.Rf != nullptr) last = P.Rf + (Tc - 1) * D;
        else {
            widen_rows(P.Rb + (Tc - 1) * D, P.r_last, 1, P.cs);
            last = P.r_last;
        }
        done += Tc;
    }
    ++P.n_run;
    P.n_rows += (uint64_t) T;
    if (P.prof) std::fprintf(stderr, "fle-basalt prompt call: %lld rows at position %lld\n", (long long) T, (long long) pos);
    if ((P.prof || P.x_check || P.x_order || P.lh.pruef || P.sel_rows > 0) && P.n_run % 8 == 0) std::fprintf(stderr, "fle-basalt %s\n", prompt_stats(P).c_str());
    return last;
}

// The lent slots get their experts back: the host's copies are the originals, so the banks hold afterwards what FLE's slot maps (and the device's mirror) say all along
void prompt_banks_return(Prompt& P) {
    Prompt::Leihe& l = P.lh;
    if (!l.weg) return;
    const double t0 = host_ms();
    CK(cudaSetDevice(P.gpu));
    CK(cudaStreamSynchronize(P.cs));     // the chain's last read of the ring
    CK(cudaStreamSynchronize(P.x_cs));   // what the ring still fetches for a chunk that does not come
    const Experts& G = *l.G;
    const size_t st[3] = {(size_t) G.g_stride, (size_t) G.u_stride, (size_t) G.d_stride};
    uint8_t* const bank[3] = {const_cast<uint8_t*>(G.gate), const_cast<uint8_t*>(G.up), const_cast<uint8_t*>(G.down)};
    P.x_dst.clear();
    P.x_src.clear();
    P.x_len.clear();
    for (int i = 0; i < l.n; ++i) {
        const int32_t key = l.own[(size_t) i];
        if (key < 0) continue;
        const Experts& E = P.W->layers[(size_t) (key / NE)].experts;
        const uint8_t* const host[3] = {E.hg, E.hu, E.hd};
        for (int k = 0; k < 3; ++k) {
            P.x_dst.push_back(bank[k] + (size_t) (l.s0 + i) * st[k]);
            P.x_src.push_back((void*) (host[k] + (size_t) (key % NE) * st[k]));
            P.x_len.push_back(st[k]);
            l.bytes += st[k];
        }
    }
    x_flush(P);
    CK(cudaStreamSynchronize(P.x_cs));
    CK(cudaGetLastError());
    if (l.pruef) {
        std::vector<uint8_t> got;
        for (size_t i = 0; i < P.x_dst.size(); ++i) {
            got.resize(P.x_len[i]);
            CK(cudaMemcpy(got.data(), P.x_dst[i], got.size(), cudaMemcpyDeviceToHost));
            ++l.geprueft;
            if (std::memcmp(got.data(), P.x_src[i], got.size()) != 0 && ++l.falsch <= 20) std::fprintf(stderr, "fle-basalt prompt check: lent slot part %zu differs from host memory after its return\n", i);
        }
    }
    for (Prompt::XSlot& x : P.xs_) x.ord = -1;
    P.x_next = 0;
    l.weg = false;
    P.W->stage.ctl->reserved[FLE_BASALT_MOECACHE_LENT] = 0;
    ++l.n_mal;
    l.ms += host_ms() - t0;
}

void prompt_rows16_broadcast(const uint16_t* e, uint16_t* R, int64_t T, cudaStream_t cs) { broadcast16(e, R, T, cs); }
void prompt_rows16_widen(const uint16_t* e, float* y, int64_t T, cudaStream_t cs) { widen_emb(e, y, T, cs); }
int prompt_caps() { return FLE_BASALT_CAPS_SAVE | FLE_BASALT_CAPS_BF16 | FLE_BASALT_CAPS_NEXT | FLE_BASALT_CAPS_EMBD_ID; }
void prompt_side_wait(Prompt& P) {
    if (P.sv != nullptr) CK(cudaStreamSynchronize(P.sv_cs));
    P.sv = nullptr;   // (it points into the caller's frame)
    if (P.next_open) CK(cudaEventSynchronize(P.next_up));
    P.next_open = false;
}

// The MTP draft layer's prompt rows (draft context catch-up of a prompt ubatch, no outputs): e = rms(embd) enorm, h_s = rms(h_s) hnorm[s], R = eh_h h_s + eh_e e
// on every stream (Q8_0 on the int8 tensor cores), the layer's attention-half hc read, then only K / V into the draft cells and the indexer (state and rows).
void prompt_mtp_rows(Prompt& P, const MtpPromptIo& io, int64_t pos0, int64_t T, const void* emb_host, const float* const* h_rows, bool bf16, uint64_t emb_id) {
    CK(cudaSetDevice(P.gpu));
    const Layer& L = *io.L;
    const MtpNextn& nx = *io.nx;
    cudaStream_t cs = P.cs;
    for (int t : {L.t_k, L.t_v, nx.eh_type})   // other block formats need the dequant scratch prompt_make binds for a main model outside Q8_0
        if (t != kQ8_0 && !(P.native && dense_ok(t))) throw std::runtime_error(std::string("mtp prompt: the draft layer's K / V or eh_proj is ") + type_name(t));
    if (nx.eh_e == nullptr || nx.eh_h == nullptr) throw std::runtime_error("mtp prompt: no eh_proj");
    if (P.inj16_mtp == nullptr) {
        P.inj16_mtp = hc8_bf16_rows(L.attn.inject, HC, D, P.owned);
        CK(cudaDeviceSynchronize());   // (made on the default stream)
    }
    struct NoProf {   // the section profile covers the main chain only (its marks are settled at the chain's end)
        Prompt& p;
        bool was;
        explicit NoProf(Prompt& q) : p(q), was(q.prof) { q.prof = false; }
        ~NoProf() { p.prof = was; }
    } no_prof(P);
    if (P.d_hptr == nullptr) {
        P.d_hptr = P.dal<const float*>((size_t) P.Tmax);
        CK(cudaHostAlloc((void**) &P.h_hptr, (size_t) P.Tmax * sizeof(float*), cudaHostAllocDefault));
    }
    const bool schmal = prompt_schmal() || fle_basalt_prows::mtp_hnorm_ganz();
    const size_t row_b = (size_t) N * (bf16 ? 2 : 4);
    const int64_t tc_max = std::min({(int64_t) P.Tmax, (int64_t) ((P.region_bytes - 7 * 256) / (schmal ? kMtpRowBytesSchmal : kMtpRowBytes)),   // what the region takes
                                     (int64_t) (P.emb_cap / row_b)});
    for (int64_t done = 0; done < T;) {
        const int64_t Tc = std::min<int64_t>(tc_max, T - done);
        rows_fill(P, io.S, pos0 + done, Tc, 0);
        for (int64_t t = 0; t < Tc; ++t) P.h_hptr[t] = h_rows[done + t];
        CK(cudaMemcpyAsync(P.d_hptr, P.h_hptr, (size_t) Tc * sizeof(float*), cudaMemcpyHostToDevice, cs));
        // the embedding rows: the target's chunk left them on the device (the draft reads the same table), or up they go
        const char* eh = (const char*) emb_host + (size_t) done * row_b;
        const void* e_dev = P.emb;
        if (emb_id != 0 && emb_id == P.emb_id && bf16 == P.emb_b16 && eh >= P.emb_src && eh + (size_t) Tc * row_b <= P.emb_src + (size_t) P.emb_n * row_b) {
            e_dev = (const char*) P.emb + (eh - P.emb_src);
            P.n_mtp_hit += (uint64_t) Tc;
        } else {
            CK(cudaMemcpyAsync(P.emb, eh, (size_t) Tc * row_b, cudaMemcpyHostToDevice, cs));
            P.emb_id = 0;
        }
        P.n_mtp_emb += (uint64_t) Tc;
        CK(cudaStreamSynchronize(cs));
        {
            Carve cv{P.region, P.region + P.region_bytes};
            float* hs = schmal ? nullptr : cv.take<float>((size_t) Tc * D);     // [4][Tc][N]
            float* hn = schmal ? nullptr : cv.take<float>((size_t) Tc * D);
            uint16_t* hn16 = cv.take<uint16_t>((size_t) Tc * D);
            float* yh = cv.take<float>((size_t) Tc * D);
            float* en = cv.take<float>((size_t) Tc * N);
            uint16_t* en16 = cv.take<uint16_t>((size_t) Tc * N);
            float* ye = cv.take<float>((size_t) Tc * N);
            if (schmal) {
                fle_basalt_prows::mtp_h_rows(P.d_hptr, nx.hnorm, hn16, Tc, EPS, cs);   // gather, norm and FP16 in one launch
            } else {
                gather_h_streams_kernel<<<dim3(8, (unsigned) Tc), 256, 0, cs>>>(P.d_hptr, hs, (int) Tc);
                CK(cudaGetLastError());
                for (int st = 0; st < HC; ++st)
                    K::native_qsa_rms_norm_weighted(hs + (size_t) st * Tc * N, nx.hnorm + (size_t) st * N, hn + (size_t) st * Tc * N, N, (int) Tc, EPS, cs);
                PF::to_f16(hn, hn16, Tc * D, cs);
            }
            if (bf16) { widen_emb((const uint16_t*) e_dev, ye, Tc, cs); e_dev = ye; }   // (ye is written two launches later)
            K::native_qsa_rms_norm_weighted((const float*) e_dev, nx.enorm, en, N, (int) Tc, EPS, cs);
            PF::to_f16(en, en16, Tc * N, cs);
            q8(P, en16, Tc, N, {{nx.eh_e, N, ye, 0}}, PF::q8::Epilogue::Store, {nx.eh_type});
            for (int st = 0; st < HC; ++st) q8(P, hn16 + (size_t) st * Tc * N, Tc, N, {{nx.eh_h, N, yh + (size_t) st * Tc * N, 0}}, PF::q8::Epilogue::Store, {nx.eh_type});
            if (P.Rf != nullptr) mtp_r_kernel<<<(unsigned) ((Tc * D + 255) / 256), 256, 0, cs>>>(yh, ye, P.Rf, (int) Tc);
            else mtp_r16_kernel<<<(unsigned) ((Tc * D + 255) / 256), 256, 0, cs>>>(yh, ye, P.Rb, (int) Tc);
            CK(cudaGetLastError());
            if (P.Rf != nullptr) PF::r_narrow(P.Rb, Tc * D, cs);
        }
        hc_half(P, L.attn, P.inj16_mtp, Tc, false, false);
        {
            Carve cv{P.region, P.region + P.region_bytes};
            float* Kc = cv.take<float>((size_t) Tc * NKV * HD);
            float* Vc = cv.take<float>((size_t) Tc * NKV * HD);
            float* raw = cv.take<float>((size_t) Tc * ID);
            q8(P, P.mixed_h, Tc, N, {{L.wk, NKV * HD, Kc, 0}, {L.wv, NKV * HD, Vc, 0}}, PF::q8::Epilogue::Store, {L.t_k, L.t_v});
            P.gemm.bf16(P.mixed_bf, L.ik_proj, raw, Tc, ID, N);
            K::QsaDecKvPost kp;
            kp.kcur = Kc; kp.vcur = Vc; kp.pos_k = P.posb + Tc * NH; kp.k_norm = L.k_norm; kp.steps = P.steps;
            kp.k_fq8 = (uint8_t*) io.k; kp.v_fq8 = (uint8_t*) io.v; kp.fq8_row_bytes = io.kv_row_bytes; kp.fq8_skip = P.d_skip; kp.fq8_rot = io.rot;
            kp.max_cells = (int) io.max_cells; kp.eps = EPS; kp.part = 1;
            K::qsa_dec_kv_post(kp, (int) Tc, io.S, K::rope_scaling(), cs);
            const K::QsaIndexerBuffers ib{io.idx_tail, io.idx_dead, io.idx_pooled, ID, io.idx_block_pos};
            K::native_qsa_indexer_append_batch(raw, Tc, pos0 + done, 0, L.ik_norm, EPS, ib, io.S, io.max_cells, K::rope_scaling(), cs);
            fle_basalt_q8::idx_cells_write_q8(raw, io.idx_pooled, (void*) io.idx, io.idx_row_bytes, pos0 + done, 0, (int) Tc, cs);
        }
        CK(cudaStreamSynchronize(cs));   // the pinned pointer staging is reused by the next chunk
        done += Tc;
    }
}

const float* prompt_rows(const Prompt& P) { return P.Rf; }
int prompt_tmax(const Prompt& P) { return P.Tmax; }
std::string prompt_stats(const Prompt& P) {
    char b[320];
    std::snprintf(b, sizeof(b), "prompt chain: %llu ubatches, %llu rows, expert grouping on the host %.1f ms", (unsigned long long) P.n_run, (unsigned long long) P.n_rows,
                  P.ms_host_group);
    std::string s = b;
    if (P.n_saved + P.n_next + P.n_mtp_hit > 0) {
        std::snprintf(b, sizeof(b), "; %llu layer states saved inside chunks; embedding rows: %llu calls sent ahead, %llu of them taken, %llu of %llu draft rows found on the device",
                      (unsigned long long) P.n_saved, (unsigned long long) P.n_next, (unsigned long long) P.n_next_hit, (unsigned long long) P.n_mtp_hit,
                      (unsigned long long) P.n_mtp_emb);
        s += b;
    }
    if (P.sel_rows > 0) {
        std::snprintf(b, sizeof(b), "; selection check: %llu of %llu rows with other cells than FLE_BASALT_PROMPT_SEL=0, %llu of %llu cells", (unsigned long long) P.sel_bad_rows,
                      (unsigned long long) P.sel_rows, (unsigned long long) P.sel_bad_cells, (unsigned long long) P.sel_cells);
        s += b;
    }
    if (!P.x_il.empty()) {
        std::snprintf(b, sizeof(b), "; experts: %.2f GB over the bus, %.2f GB from the MoE cache, %llu slots missed, %llu copies in %llu calls, %llu fills %.1f ms on the host",
                      P.x_bytes / 1e9, P.x_bank_bytes / 1e9, (unsigned long long) P.x_miss, (unsigned long long) P.x_copies, (unsigned long long) P.x_calls,
                      (unsigned long long) P.x_fills, P.x_ms);
        s += b;
        if (P.lh.on) {
            std::snprintf(b, sizeof(b), "; ring in lent cache slots: %llu times given back, %.2f GB, %.1f ms each%s", (unsigned long long) P.lh.n_mal, P.lh.bytes / 1e9,
                          P.lh.n_mal > 0 ? P.lh.ms / (double) P.lh.n_mal : 0.0, P.lh.weg ? " (lent now)" : "");
            s += b;
            if (P.lh.pruef) {
                std::snprintf(b, sizeof(b), "; lent slots check: %llu parts compared, %llu wrong", (unsigned long long) P.lh.geprueft, (unsigned long long) P.lh.falsch);
                s += b;
            }
        }
        if (P.x_check) {
            std::snprintf(b, sizeof(b), "; check: %llu experts compared (%llu from the MoE cache), %llu parts wrong", (unsigned long long) P.x_checked, (unsigned long long) P.x_checked_banks,
                          (unsigned long long) P.x_bad);
            s += b;
        }
        if (P.x_order) {
            std::snprintf(b, sizeof(b), "; order check: %llu sums before and after use, %llu wrong", (unsigned long long) P.x_checked, (unsigned long long) P.x_bad);
            s += b;
        }
    }
    if (P.prof && P.prof_rows > 0) {
        double tot = 0;
        for (const auto& x : P.psum) tot += x.second;
        std::snprintf(b, sizeof(b), "; sections in ms per 1k rows (%.0f rows, %.1f in all):", P.prof_rows, tot / P.prof_rows * 1000.0);
        s += b;
        for (const auto& x : P.psum) {
            std::snprintf(b, sizeof(b), " %s %.2f;", x.first.c_str(), x.second / P.prof_rows * 1000.0);
            s += b;
        }
    }
    return s;
}

}  // namespace fle_basalt
