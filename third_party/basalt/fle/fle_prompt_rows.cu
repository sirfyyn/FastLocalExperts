// fle_prompt_rows.cu - FLE code (MIT like the rest of FLE): the prompt chain's row kernels between the attention half's projections and its attention
// (FLE 2.2), for the smaller rows of fle_prompt.cu:
//
//   q_rows_f16       the query heads out of q | gate (FP32, or BF16 with FLE_BASALT_PROMPT_QKV16=1): RMS norm, RoPE, FLE's K rotation, as FP16 rows - what the
//                    attention kernel rounded the FP32 rows to while it staged them (qsa_dec_q_post's arithmetic, the same bits after that rounding)
//   kv_rows_bf16     K (norm, RoPE, rotation) and V (rotation) of BF16 rows straight into FLE's q8_0 cells (qsa_dec_kv_post's arithmetic)
//   mtp_h_rows       the draft layer's h rows: gathered, normed per stream (native_qsa_rms_norm_weighted's arithmetic) and stored as FP16 in one launch
//
// The device helpers (norm, RoPE, FWHT, ggml's q8_0 rule) are qsa_dec_fused_body.inc's (Basalt, MIT, with FLE's S5 changes), compiled here once more in a
// namespace of its own; like qsa_dec_fused.cu this file is built with --use_fast_math.
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/kv_k8v5.cuh"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "basalt/log.hpp"

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
using models::qwen4exp::kA3b;
#define Q4_NS fle_prompt_rows_a3b
#define Q4_SHAPE kA3b
#include "models/qwen4exp/kernels/qsa_dec_fused_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

namespace fle_prompt_rows_a3b {
namespace {

__device__ __forceinline__ float ld_row(const float* p) { return *p; }
__device__ __forceinline__ float ld_row(const uint16_t* p) { return __uint_as_float((uint32_t) *p << 16); }

// block (row, query head): thread d holds value d of the head's 256
template <bool TAB, class ST>
__global__ void __launch_bounds__(THREADS) q_rows_kernel(const ST* __restrict__ q_full, const float* __restrict__ q_norm, uint16_t* __restrict__ out, long long pos0,
                                                         int n_head, int rot, float eps, RopeArgs ra) {
    __shared__ float row[HD];
    __shared__ float sums[32];
    const int d = threadIdx.x, b = blockIdx.x;
    const float x = ld_row(q_full + (size_t) b * 2 * HD + d);
    const float scale = norm_scale256(x, d, HD, eps, sums);
    row[d] = scale * x * q_norm[d];
    __syncthreads();
    rope_row<TAB>(row, (int) (pos0 + b / n_head), d, ra);
    float q[] = {row[d]};
    if (rot) fwht_row(q, row, d);
    out[(size_t) b * HD + d] = __half_as_ushort(__float2half_rn(q[0]));
}

// block (row t0 + b / n_kv, KV head): K and V of the row into FLE's cells (cell = position)
template <bool TAB>
__global__ void __launch_bounds__(THREADS) kv_rows_kernel(const uint16_t* __restrict__ K, const uint16_t* __restrict__ V, const float* __restrict__ k_norm,
                                                          unsigned char* __restrict__ k_cells, unsigned char* __restrict__ v_cells, long long row_bytes, long long pos0,
                                                          int t0, int n_kv, int rot, float eps, RopeArgs ra) {
    __shared__ float row[HD];
    __shared__ float sums[32];
    const int d = threadIdx.x, t = t0 + (int) blockIdx.x / n_kv, h = (int) blockIdx.x % n_kv;
    const long long pos = pos0 + t;
    const size_t at = ((size_t) t * n_kv + h) * HD + d;
    const float x = ld_row(K + at);
    const float scale = norm_scale256(x, d, HD, eps, sums);
    row[d] = scale * x * k_norm[d];
    __syncthreads();
    rope_row<TAB>(row, (int) pos, d, ra);
    float k[] = {row[d]};
    if (rot & 1) fwht_row(k, row, d);
    float v = ld_row(V + at);
    if (rot & 2) {
        __syncthreads();   // fwht_row's last exchange (or the read of row[d]) is done
        v = fle_fwht64(v, row, d);
    }
    const long long off = pos * row_bytes + (long long) h * (HD / 32 * 34) + (d >> 5) * 34;
    fle_q8_0_store(k[0], d & 31, k_cells + off, true);
    fle_q8_0_store(v, d & 31, v_cells + off, true);
}

constexpr int HN = 2048, HS = 4;   // a stream's width, the streams of an h row

// block (stream, row): 1024 threads, two values each, native_qsa.cu's norm<1024> over the row's stream, FP16 rows [stream][T][2048]
__global__ void __launch_bounds__(1024) mtp_h_rows_kernel(const float* const* __restrict__ rows, const float* __restrict__ gamma, uint16_t* __restrict__ out, int T,
                                                          float epsilon) {
    __shared__ float sums[32];
    const int tid = threadIdx.x, st = blockIdx.x, t = blockIdx.y, lane = tid % 32;
    const float* in = rows[t] + (size_t) st * HN;
    const float x0 = in[tid], x1 = in[tid + 1024];
    float partial = 0.0f;
    partial += x0 * x0;
    partial += x1 * x1;
    partial = warp_sum(partial);
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = sums[lane];
    partial = warp_sum(partial);
    const float mean = partial / HN;
    const float scale = rsqrtf(mean + epsilon);
    const float* g = gamma + (size_t) st * HN;
    uint16_t* o = out + ((size_t) st * T + t) * HN;
    o[tid] = __half_as_ushort(__float2half_rn(scale * x0 * g[tid]));
    o[tid + 1024] = __half_as_ushort(__float2half_rn(scale * x1 * g[tid + 1024]));
}

// FLE_MTP_HNORM_VOLL: the same with one RMS over the row's four streams (norm<1024> on 8192 values: a thread's eight in ascending order)
__global__ void __launch_bounds__(1024) mtp_h_rows_ganz_kernel(const float* const* __restrict__ rows, const float* __restrict__ gamma, uint16_t* __restrict__ out, int T,
                                                               float epsilon) {
    __shared__ float sums[32];
    const int tid = threadIdx.x, st = blockIdx.x, t = blockIdx.y, lane = tid % 32;
    const float* in = rows[t];
    float partial = 0.0f;
    for (int c = tid; c < HS * HN; c += 1024) {
        const float x = in[c];
        partial += x * x;
    }
    partial = warp_sum(partial);
    if (lane == 0) sums[tid / 32] = partial;
    __syncthreads();
    partial = sums[lane];
    partial = warp_sum(partial);
    const float mean = partial / (HS * HN);
    const float scale = rsqrtf(mean + epsilon);
    uint16_t* o = out + ((size_t) st * T + t) * HN;
    for (int c = tid; c < HN; c += 1024) o[c] = __half_as_ushort(__float2half_rn(scale * in[st * HN + c] * gamma[st * HN + c]));
}

void launched(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
template <class ST>
void q_rows_launch(const ST* q_full, const float* q_norm, uint16_t* q16, long long pos0, unsigned blocks, int n_head, int rot, float eps, const RopeArgs& ra, cudaStream_t st) {
    if (ra.rt.cos != nullptr) q_rows_kernel<true, ST><<<blocks, THREADS, 0, st>>>(q_full, q_norm, q16, pos0, n_head, rot, eps, ra);
    else q_rows_kernel<false, ST><<<blocks, THREADS, 0, st>>>(q_full, q_norm, q16, pos0, n_head, rot, eps, ra);
}
void scaling_ok(const RopeScaling& scaling) {
    if (const char* why = rope_scaling_invalid(scaling)) throw std::runtime_error(std::string("prompt rows: rope scaling: ") + why);
}

}  // namespace
}  // namespace fle_prompt_rows_a3b
}  // namespace basalt::kernels

namespace fle_basalt_prows {

namespace KR = basalt::kernels::fle_prompt_rows_a3b;

// q_full [T][n_head][512] (query | gate) FP32 or (bf16) BF16 -> q16 [T][n_head][256] FP16; row t at position pos0 + t
void q_rows_f16(const void* q_full, bool bf16, const float* q_norm, uint16_t* q16, int64_t pos0, int64_t T, int n_head, bool rot, float eps,
                const basalt::kernels::RopeScaling& scaling, cudaStream_t st) {
    if (T <= 0) return;
    KR::scaling_ok(scaling);
    const KR::RopeArgs ra = KR::rope_args(scaling);
    const unsigned blocks = (unsigned) (T * n_head);
    if (bf16) KR::q_rows_launch(static_cast<const uint16_t*>(q_full), q_norm, q16, (long long) pos0, blocks, n_head, rot ? 1 : 0, eps, ra, st);
    else KR::q_rows_launch(static_cast<const float*>(q_full), q_norm, q16, (long long) pos0, blocks, n_head, rot ? 1 : 0, eps, ra, st);
    KR::launched("prompt q rows");
}

// K, V [T][n_kv][256] BF16 -> FLE's q8_0 cells pos0 + t of the rows t >= n_skip; rot: FLE's rotation of its cells (bit 0 K, bit 1 V)
void kv_rows_bf16(const uint16_t* K, const uint16_t* V, const float* k_norm, void* k_cells, void* v_cells, int64_t row_bytes, int64_t pos0, int64_t T, int64_t n_skip,
                  int n_kv, int rot, float eps, const basalt::kernels::RopeScaling& scaling, cudaStream_t st) {
    if (T <= n_skip) return;
    KR::scaling_ok(scaling);
    const KR::RopeArgs ra = KR::rope_args(scaling);
    const unsigned blocks = (unsigned) ((T - n_skip) * n_kv);
    unsigned char *kc = static_cast<unsigned char*>(k_cells), *vc = static_cast<unsigned char*>(v_cells);
    if (ra.rt.cos != nullptr)
        KR::kv_rows_kernel<true><<<blocks, KR::THREADS, 0, st>>>(K, V, k_norm, kc, vc, (long long) row_bytes, (long long) pos0, (int) n_skip, n_kv, rot, eps, ra);
    else
        KR::kv_rows_kernel<false><<<blocks, KR::THREADS, 0, st>>>(K, V, k_norm, kc, vc, (long long) row_bytes, (long long) pos0, (int) n_skip, n_kv, rot, eps, ra);
    KR::launched("prompt k / v rows");
}

// FLE_MTP_HNORM_VOLL=1: the draft head's hidden norm over the whole width (the same switch in fle_shadow.cu and in FLE's graph, which sets it from the draft file's field fle.mtp.hnorm)
bool mtp_hnorm_ganz() {
    static const bool on = [] { const char* e = std::getenv("FLE_MTP_HNORM_VOLL"); return e != nullptr && std::atoi(e) != 0; }();
    return on;
}

// rows: device array of T device pointers to h rows [4][2048] FP32; gamma [4][2048]; hn16 [4][T][2048] FP16
void mtp_h_rows(const float* const* rows, const float* gamma, uint16_t* hn16, int64_t T, float eps, cudaStream_t st) {
    if (T <= 0) return;
    if (T > 65535) throw std::runtime_error("mtp prompt: too many h rows for one launch");
    if (mtp_hnorm_ganz()) KR::mtp_h_rows_ganz_kernel<<<dim3((unsigned) KR::HS, (unsigned) T), 1024, 0, st>>>(rows, gamma, hn16, (int) T, eps);
    else
    KR::mtp_h_rows_kernel<<<dim3((unsigned) KR::HS, (unsigned) T), 1024, 0, st>>>(rows, gamma, hn16, (int) T, eps);
    KR::launched("mtp h rows");
}

}  // namespace fle_basalt_prows
