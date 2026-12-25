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
//             qsa_dec_q_post, qsa_block_scores + qsa_block_topk in row windows, qsa_dec_attn over FLE's q8_0 rows (mode 7) in row batches,
//             the gated rows -> FP16 -> attn_output
//   MoE       router + shexp gate in one launch, route (top-8, renormalised), shared expert (Q8_0 gate/up -> SwiGLU FP16 -> down), the routed
//             experts through llama.cpp's MMQ (moe_mmq.cu) IN PLACE in FLE's stacked expert tensors (a pointer table per product; the
//             grouping of the (token, k) pairs by expert on the host, one stream sync per layer as in Basalt), moe_combine
//   PLE       layer 1: R widened to FP32, key / value as BF16 GEMMs, native_ple_postops_batch (the per-token arithmetic, history advanced)
// Rows of a ubatch larger than the chunk (FLE_BASALT_PROMPT_CHUNK, default 4096) run as consecutive chunks.
#include "fle_weights.h"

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
#include <vector>

#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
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
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include "fle_prompt.h"

namespace fle_basalt_pattn {   // stage 3: fle_prompt_attn.cu (Apache-2.0 section, Nr. 1977)
size_t union_scratch_bytes(int64_t n_q);
void union_attn(const float* q, const void* k_cells, const void* v_cells, long long row_bytes, bool vrot, const int32_t* ids, const int32_t* steps, int64_t cap,
                int64_t n_q, int n_kv_heads, const float* q_full, float* attn, uint16_t* out16, void* scratch, cudaStream_t st);
}  // namespace fle_basalt_pattn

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

__global__ void scatter_rows_kernel(const float* __restrict__ src, const int32_t* __restrict__ idx, char* __restrict__ dst, long long ld, int n) {
    const int r = blockIdx.y;
    if (r >= n) return;
    const float4* s = (const float4*) (src + (size_t) r * D);
    float4* d = (float4*) (dst + (long long) (idx ? idx[r] : r) * ld);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < D / 4; i += gridDim.x * blockDim.x) d[i] = s[i];
}

}  // namespace

struct Prompt {
    const Weights* W = nullptr;
    PF::HcCombine comb{};   // FLE_BASALT_PROMPT_D16: the routed experts' BF16 rows, summed by the next hc read (cleared there)
    int gpu = 0, Tmax = 0;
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
    float* Rf = nullptr;                    // [Tmax][D] FP32 allocation; R's BF16 rows live in its first half (Rb)
    uint16_t* Rb = nullptr;
    float *emb = nullptr, *ple_emb = nullptr, *inj = nullptr, *grs = nullptr, *lo = nullptr, *gated = nullptr, *mixed = nullptr;
    uint16_t *xn16 = nullptr, *lo16 = nullptr, *mixed_bf = nullptr, *mixed_h = nullptr, *bo = nullptr;
    int32_t *steps = nullptr, *posb = nullptr, *d_skip = nullptr;
    void* plane = nullptr;
    size_t plane_bytes = 0;
    uint8_t* region = nullptr;
    size_t region_bytes = 0;
    // host staging
    std::vector<int32_t> h_steps, h_pos;
    int32_t* h_ids = nullptr;               // pinned [Tmax * KT]
    uint8_t* h_pack = nullptr;              // pinned: slot, src, bounds, pointer tables
    uint8_t* d_pack = nullptr;
    size_t pack_bytes = 0;
    int32_t* ident = nullptr;               // identity row map [Tmax * KT]
    int32_t* d_hidx = nullptr;              // the h rows' destinations
    int32_t* h_hidx = nullptr;              // pinned
    uint16_t* up16 = nullptr;               // [D][LR]: the half's hc up rows as BF16 (hc8g_bf16_kernel)
    // FP8 hyper-connections (opt-in FLE_BASALT_PROMPT_HC8=1; default the BF16 path): E4M3 rows with BF16 row scales of each half's down [256][8192] and up [8192][256]
    struct Hc8f {
        uint8_t *dq = nullptr, *uq = nullptr;
        uint16_t *ds = nullptr, *us = nullptr;
    };
    Hc8f hcf[NL][2];
    bool fp8 = false;
    uint8_t *xq8 = nullptr, *lq8 = nullptr;   // the normed rows' E4M3 image [T][D], the SiLU rows' [T][LR]
    float *xs = nullptr, *ls = nullptr;       // their row scales [T]
    int64_t attn_stride = 0;                // scratch floats a query of qsa_dec_attn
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
        for (void* p : owned) cudaFree(p);
        if (h_ids) cudaFreeHost(h_ids);
        if (h_pack) cudaFreeHost(h_pack);
        if (h_hidx) cudaFreeHost(h_hidx);
        if (h_hptr) cudaFreeHost(h_hptr);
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
size_t qsa_region_fixed(int64_t T, int64_t cap) {
    return a256(fle_basalt_pattn::union_scratch_bytes(T)) + a256((size_t) T * NH * 2 * HD * 4) + 2 * a256((size_t) T * NKV * HD * 4) + a256((size_t) T * NH * HD * 4) + a256((size_t) T * ID * 4) +
           a256((size_t) T * IQ * ID * 4) + a256((size_t) T * cap * 4) + 2 * a256((size_t) T * NH * HD * 4) + a256((size_t) T * NH * HD * 2);
}
constexpr size_t kScoreFloats = 8u << 20;   // the block scores of one row window (32 MiB)
size_t moe_region(int64_t T) {
    const int64_t R = T * KT;
    return a256((size_t) T * NE * 4) + 2 * a256((size_t) R * 4) + a256((size_t) T * 4) + 2 * a256((size_t) T * SFF * 2) + a256((size_t) T * N * 2) +
           a256(PF::mmq::q8_bytes(R, N)) + a256((size_t) R * 2 * FF * 4) + a256((size_t) R * FF * 4) + a256(PF::mmq::q8_bytes(R, FF)) + a256((size_t) R * N * 4);
}
size_t ple_region(int64_t T) { return 2 * a256((size_t) T * D * 4) + a256((size_t) T * N * 4) + a256((size_t) T * 4 * 4) + a256((size_t) T * N * 2); }

}  // namespace

// dense weights the chain takes: Q8_0 on the int8 tensor cores, any other block format of dequant_bf16.cu (Q6_K of the 24 GB quant) dequantized per product
static bool dense_ok(int t) { return t == kQ8_0 || basalt::kernels::dequant_bf16_supported(t); }

// whether the chain takes these weights (types and places only, nothing allocated); native: a dense weight outside Q8_0
bool prompt_takes(const Weights& W, std::string& why, bool& native) {
    native = false;
    // what this path takes: every dense projection Q8_0, the experts resident in FLE's stacked tensors in MMQ types, no MoE cache
    for (int il = 0; il < NL; ++il) {
        const Layer& L = W.layers[(size_t) il];
        auto need_q8 = [&](int t, const char* what) {
            if (!dense_ok(t)) { why = std::string("layer ") + std::to_string(il) + " " + what + " is " + type_name(t) + ", not a format of the prompt path"; return false; }
            native = native || t != kQ8_0;
            return true;
        };
        if (L.qsa) {
            if (!need_q8(L.t_q, "attn_q") || !need_q8(L.t_k, "attn_k") || !need_q8(L.t_v, "attn_v") || !need_q8(L.t_o, "attn_output")) return false;
        } else if (!need_q8(L.t_q, "attn_qkv") || !need_q8(L.t_z, "attn_gate") || !need_q8(L.t_o, "ssm_out")) {
            return false;
        }
        if (!need_q8(L.shexp.gate_type, "shexp gate") || !need_q8(L.shexp.up_type, "shexp up") || !need_q8(L.shexp.down_type, "shexp down")) return false;
        const Experts& E = L.experts;
        if (E.stage || E.gate == nullptr || E.up == nullptr || E.down == nullptr) { why = "layer " + std::to_string(il) + ": experts not resident in FLE's stacked tensors"; return false; }
        for (int t : {E.gu_type, E.up_type, E.d_type})
            if (!PF::mmq::supported(t) || !PF::mmq::fits(t, t == E.d_type ? N : FF)) { why = std::string("layer ") + std::to_string(il) + ": expert type " + type_name(t) + " has no MMQ tile"; return false; }
        if (L.router == nullptr || L.shexp_gate == nullptr) { why = "router not BF16"; return false; }
        if (!L.qsa && (L.w_alpha == nullptr || L.w_beta == nullptr)) { why = "beta/alpha not BF16"; return false; }
    }
    if (W.ple1.key_bf16 == nullptr || W.ple1.value_bf16 == nullptr) { why = "PLE key/value not BF16"; return false; }
    if (!dense_ok(W.head.t_out) || W.head.w == nullptr) { why = std::string("output.weight is ") + type_name(W.head.t_out) + ", not a format of the prompt head"; return false; }
    return true;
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
    P.fp8 = std::getenv("FLE_BASALT_PROMPT_HC8") != nullptr && std::strcmp(std::getenv("FLE_BASALT_PROMPT_HC8"), "1") == 0;
    // one block for all of them (single allocations would each round up to the allocator's pages)
    const size_t half_bytes = a256((size_t) LR * D) + a256((size_t) LR * 2) + a256((size_t) D * LR) + a256((size_t) D * 2);
    uint8_t* slab = P.fp8 ? P.dal<uint8_t>(half_bytes * NL * 2) : nullptr;
    for (int il = 0; il < NL && P.fp8; ++il) {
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
        P.xq8 = P.dal<uint8_t>((size_t) T * D); P.xs = P.dal<float>((size_t) T);
        P.lq8 = P.dal<uint8_t>((size_t) T * LR); P.ls = P.dal<float>((size_t) T);
    }
    P.Rf = P.dal<float>((size_t) T * D);
    P.Rb = (uint16_t*) P.Rf;
    P.emb = P.dal<float>((size_t) T * N);
    P.ple_emb = P.dal<float>((size_t) T * N);
    P.inj = P.dal<float>((size_t) T * HC);
    P.grs = P.dal<float>((size_t) T * HC);
    P.xn16 = P.dal<uint16_t>((size_t) T * D);
    P.lo = P.dal<float>((size_t) T * LR);
    P.lo16 = P.dal<uint16_t>((size_t) T * LR);
    P.up16 = P.dal<uint16_t>((size_t) D * LR);
    P.gated = P.dal<float>((size_t) PF::kUpMixMinT * D);   // only a chunk below kUpMixMinT rows takes the two-step up product
    P.mixed = P.dal<float>((size_t) T * N);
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
    P.pack_bytes = (size_t) 2 * T * KT * 4 + (size_t) (NE + 1) * 4 + 256 + (size_t) 3 * NE * 8;
    CK(cudaHostAlloc((void**) &P.h_pack, P.pack_bytes, cudaHostAllocDefault));
    P.d_pack = P.dal<uint8_t>(P.pack_bytes);
    P.h_steps.assign((size_t) T * K::kStepCount, 0);
    P.h_pos.assign((size_t) T * (NH + NKV + IQ), 0);
    // the shared region: the largest of the attention halves (GDN; QSA with its score window and attention scratch), the MoE half, the PLE block
    P.attn_stride = (int64_t) K::qsa_decode_attn_scratch_floats(io.cap, io.S);
    const size_t attn_batch_bytes = a256((size_t) 256 * P.attn_stride * 4);   // attention in batches of up to 256 rows
    const size_t qsa = qsa_region_fixed(T, io.cap) + a256(kScoreFloats * 4) + attn_batch_bytes;
    P.region_bytes = std::max({gdn_region(T), qsa, moe_region(T), ple_region(T)});
    P.region = P.dal<uint8_t>(P.region_bytes);
    // Basalt's Gemm: dequant / plane scratch of 16 Mi BF16 (the largest q8 plane set: qkv + z 12288 x 2048, or q|k|v 9216 x 2048), 32 MiB cuBLAS workspace
    if (!P.gemm.init(cs, (int64_t) 16 << 20, why)) return nullptr;
    P.gemm.bind_i8(P.plane, P.plane_bytes);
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
    CK(cudaStreamSynchronize(cs));
    cudaMemGetInfo(&f1, &tot);
    std::fprintf(stderr, "fle-basalt prompt: stage 1b chain for chunks of %d rows: %.1f MiB device memory (region %.1f MiB: GDN %.0f, QSA %.0f, MoE %.0f, PLE %.0f), %.0f MiB free\n", Tmax,
                 ((double) f0 - (double) f1) / 1048576.0, P.region_bytes / 1048576.0, gdn_region(T) / 1048576.0, qsa / 1048576.0, moe_region(T) / 1048576.0, ple_region(T) / 1048576.0,
                 f1 / 1048576.0);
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

// the hc read of one half (unless the previous write already did it), its down product, the SiLU and the up product with the mix
void hc_half(Prompt& P, const HcHalf& H, const uint16_t* inj16, int64_t T, bool normed, bool want_f32, const Prompt::Hc8f* f8 = nullptr) {
    cudaStream_t cs = P.cs;
    pmark(P, "hc read+down+up");
    if (f8 != nullptr) {   // FP8: the read's E4M3 image, the down product on the FP8 tensor cores, SiLU + E4M3 + up + mix in one kernel (Basalt's 2048-wide chain)
        float* m32 = want_f32 ? P.mixed : nullptr;
        if (!normed) PF::hc_read_f8(P.Rb, nullptr, P.inj, H.norm, inj16, EPS, P.grs, P.xq8, P.xs, T, cs);
        pmark(P, "hc down");
        K::Fp8A8Gemm fg;
        fg.x = P.xq8; fg.x_scales = P.xs; fg.w = f8->dq; fg.w_scales = f8->ds; fg.rows = LR; fg.k = D; fg.tokens = (int) T;
        K::fp8_a8_gemm_f32(fg, P.lo, cs);
        pmark(P, "hc silu+up+mix");
        PF::gr_up_mix_f8(P.lo, P.lq8, P.ls, f8->uq, f8->us, (const uint16_t*) P.Rb, P.grs, H.norm, m32, P.mixed_bf, P.mixed_h, T, cs);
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
    const int* t = types.begin();
    for (const PF::Gemm::Q8Out& o : outs) {
        const int ty = *t++;
        if (ty == kQ8_0) v.push_back(o);
        else if (epi == PF::q8::Epilogue::StoreBF16) P.gemm.native_bf16(X, ty, o.W_blocks, (uint16_t*) o.Y, T, o.N, Kin, o.ldy);
        else P.gemm.native(X, ty, o.W_blocks, (float*) o.Y, T, o.N, Kin, o.ldy);
    }
    if (!v.empty()) P.gemm.q8_multi(X, T, Kin, v.data(), (int) v.size(), epi);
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
    K::gdn_recurrence_bf16(state, conv, qkv, L.conv_w, gate, beta, z, L.gamma, EPS, work, y, T, cs, K::GdnGate::Sigmoid, nullptr, nullptr, yn, nullptr, HV, nullptr,
                           nullptr);
    pmark(P, "gdn out");
    PF::bf16_to_f16(yn, yn, T * ZV, cs);
    q8(P, yn, T, ZV, {{L.wo, N, P.bo, 0}}, PF::q8::Epilogue::StoreBF16, {L.t_o});
}

void qsa_half(Prompt& P, const Layer& L, const PromptIo& io, int il, int64_t pos0, int64_t T, int n_skip) {
    cudaStream_t cs = P.cs;
    const K::QsaShapes& S = io.S;
    const K::RopeScaling& rs_ = K::rope_scaling();
    const int64_t cap = io.cap;
    Carve cv{P.region, P.region + P.region_bytes};
    float* Qf = cv.take<float>((size_t) T * NH * 2 * HD);
    float* Kc = cv.take<float>((size_t) T * NKV * HD);
    float* Vc = cv.take<float>((size_t) T * NKV * HD);
    float* qcur = cv.take<float>((size_t) T * NH * HD);
    float* raw = cv.take<float>((size_t) T * ID);
    float* qidx = cv.take<float>((size_t) T * IQ * ID);
    int32_t* sel = cv.take<int32_t>((size_t) T * cap);
    float* attn32 = cv.take<float>((size_t) T * NH * HD);
    float* attnu = cv.take<float>((size_t) T * NH * HD);   // the attention before the gate
    uint16_t* attn_h = cv.take<uint16_t>((size_t) T * NH * HD);
    float* scores = cv.take<float>(kScoreFloats);
    void* utiles = cv.take<uint8_t>(fle_basalt_pattn::union_scratch_bytes(T));
    const size_t left = (size_t) (cv.end - cv.at);
    const int64_t ab_rows = std::max<int64_t>(1, std::min<int64_t>(256, (int64_t) (left / 4 - 64) / std::max<int64_t>(P.attn_stride, 1)));
    float* ascratch = cv.take<float>((size_t) ab_rows * P.attn_stride);
    pmark(P, "qsa proj");
    // the projections: q | k | v Q8_0 in one product, the indexer's two BF16
    q8(P, P.mixed_h, T, N, {{L.wq, NH * 2 * HD, Qf, 0}, {L.wk, NKV * HD, Kc, 0}, {L.wv, NKV * HD, Vc, 0}}, PF::q8::Epilogue::Store, {L.t_q, L.t_k, L.t_v});
    P.gemm.bf16(P.mixed_bf, L.iq_proj, qidx, T, IQ * ID, N);
    P.gemm.bf16(P.mixed_bf, L.ik_proj, raw, T, ID, N);
    pmark(P, "qsa kv+indexer+q");
    // K (normed, roped, rotated like FLE's cells) and V as q8_0 into FLE's cells; rows before n_skip stay FLE's
    {
        K::QsaDecKvPost kp;
        kp.kcur = Kc; kp.vcur = Vc; kp.pos_k = P.posb + T * NH; kp.k_norm = L.k_norm; kp.steps = P.steps;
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
        qp.q_full = Qf; qp.qcur = qcur; qp.pos_q = P.posb; qp.q_norm = L.q_norm; qp.q_idx = qidx;
        qp.pos_i = P.posb + T * (NH + NKV); qp.idx_q_norm = L.iq_norm; qp.eps = EPS; qp.rot = (io.rot & 1) != 0; qp.part = 1;
        K::qsa_dec_q_post(qp, (int) T, S, rs_, cs);
        qp.rot = false; qp.part = 2;
        K::qsa_dec_q_post(qp, (int) T, S, rs_, cs);
    }
    pmark(P, "qsa select");
    // block scores and the top-k cells, in row windows (a window's score rows are as wide as its last row reaches)
    for (int64_t t0 = 0; t0 < T;) {
        const int32_t* hs_last = P.h_steps.data() + (size_t) (T - 1) * K::kStepCount;
        (void) hs_last;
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
    pmark(P, "qsa attention");
    // measurement only (FLE_BASALT_PROMPT_WEG, bit 0): the attention left out (wrong outputs; the ceiling of a faster attention in the real window)
    static const int weg = std::getenv("FLE_BASALT_PROMPT_WEG") != nullptr ? std::atoi(std::getenv("FLE_BASALT_PROMPT_WEG")) : 0;
    // stage 3 (default; FLE_BASALT_PROMPT_ATTN=0: the decode kernel in row batches): the query-tile block union over FLE's q8_0 cells, gated FP16 rows
    static const bool union_on = std::getenv("FLE_BASALT_PROMPT_ATTN") == nullptr || std::strcmp(std::getenv("FLE_BASALT_PROMPT_ATTN"), "0") != 0;
    if (!(weg & 1) && union_on) {
        fle_basalt_pattn::union_attn(qcur, io.k[il], io.v[il], io.kv_row_bytes, (io.rot & 2) != 0, sel, P.steps, cap, T, NKV, Qf, attnu, attn_h, utiles, cs);
    } else if (!(weg & 1)) {
        K::QsaAttnPools pools;
        pools.k_fq8 = (const uint8_t*) io.k[il]; pools.v_fq8 = (const uint8_t*) io.v[il]; pools.fq8_row_bytes = io.kv_row_bytes; pools.fq8_vrot = (io.rot & 2) != 0;
        for (int64_t t0 = 0; t0 < T; t0 += ab_rows) {
            const int64_t nb = std::min(ab_rows, T - t0);
            K::qsa_dec_attn(qcur + t0 * NH * HD, pools, sel + t0 * cap, P.steps + t0 * K::kStepCount, cap, S, ascratch, attnu + t0 * NH * HD, nb, cs,
                            Qf + t0 * NH * 2 * HD, attn32 + t0 * NH * HD, nullptr, nullptr);
        }
    }
    pmark(P, "qsa out");
    if (!union_on || (weg & 1)) PF::to_f16(attn32, attn_h, T * NH * HD, cs);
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
    cudaStream_t cs = P.cs;
    const int64_t R = T * KT;
    const Experts& E = L.experts;
    void* xa = cv.take<uint8_t>(FU::act_bytes(T, N));
    void* gscr = cv.take<uint8_t>(FU::group_bytes(R, NE));
    int32_t* slot = cv.take<int32_t>((size_t) R);
    int32_t* srcr = cv.take<int32_t>((size_t) R);
    void* ha = cv.take<uint8_t>(FU::act_bytes(R, FF));
    // FLE_BASALT_PROMPT_COMBINE=1: the combine inside the down kernel (weighted atomic adds into an FP32 row per token) instead of the slot rows Dm
    // and moe_combine (default off until measured)
    // (the value is the width of the atomic adds: 1 float, 2 float2, 4 float4)
    static const int comb_vec = std::getenv("FLE_BASALT_PROMPT_COMBINE") != nullptr ? std::atoi(std::getenv("FLE_BASALT_PROMPT_COMBINE")) : 0;
    static const bool comb = comb_vec != 0;
    // FLE_BASALT_PROMPT_D16 (default on, 0 = off; lossy: KLD +0.00008 on the quality ruler, prompt -1.7 %, 22.12.2026): the down rows as BF16, the combine inside the next hc read as in Basalt's FP4 path
    static const bool d16 = !comb && (std::getenv("FLE_BASALT_PROMPT_D16") == nullptr || std::atoi(std::getenv("FLE_BASALT_PROMPT_D16")) != 0);
    float* Dm = comb ? nullptr : cv.take<float>((size_t) R * N);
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
    PF::swiglu_pair_f16(sgate, sup, sgate, T, SFF, cs);
    q8(P, sgate, T, SFF, {{L.shexp.down_data, N, shared, 0}}, PF::q8::Epilogue::StoreBF16, {L.shexp.down_type});
    ptap(P, L.il, "shared", shared, N, N, kTapBF16);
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

void moe_half(Prompt& P, const Layer& L, int64_t T) {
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
    if (moe_fused_ok(L)) {
        moe_fused(P, L, T, cv, logits, ids, w, sg, sgate, sup, shared);
        return;
    }
    void* Xq = cv.take<uint8_t>(PF::mmq::q8_bytes(R, N));
    float* GU = cv.take<float>((size_t) R * 2 * FF);
    float* H = cv.take<float>((size_t) R * FF);
    void* Hq = cv.take<uint8_t>(PF::mmq::q8_bytes(R, FF));
    float* Dm = cv.take<float>((size_t) R * N);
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
        ptr_h[j] = E.gate + (size_t) e * E.g_stride;
        ptr_h[NE + j] = E.up + (size_t) e * E.u_stride;
        ptr_h[2 * NE + j] = E.down + (size_t) e * E.d_stride;
    }
    bounds_h[n] = (int32_t) R;
    P.ms_host_group += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count() - tg0;
    CK(cudaMemcpyAsync(P.d_pack, P.h_pack, ptr_off + (size_t) 3 * NE * 8, cudaMemcpyHostToDevice, cs));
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
    static const bool swq = std::getenv("FLE_BASALT_PROMPT_SWQ") == nullptr || std::strcmp(std::getenv("FLE_BASALT_PROMPT_SWQ"), "0") != 0;
    if (swq) {
        PF::mmq::swiglu_clamped_quantize(GU, nullptr, Hq, E.d_type, R, FF, INFINITY, cs);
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
    Carve cv{P.region, P.region + P.region_bytes};
    float* key = cv.take<float>((size_t) T * D);
    float* qn = cv.take<float>((size_t) T * D);
    float* val = cv.take<float>((size_t) T * N);
    float* gate = cv.take<float>((size_t) T * 4);
    uint16_t* e16 = cv.take<uint16_t>((size_t) T * N);
    pmark(P, "ple");
    PF::r_widen(P.Rb, T * D, cs);
    PF::to_bf16(P.ple_emb, e16, T * N, cs);
    P.gemm.bf16(e16, W.ple1.key_bf16, key, T, D, N);
    P.gemm.bf16(e16, W.ple1.value_bf16, val, T, N, N);
    K::native_ple_postops_batch(key, P.Rf, val, io.ple_hist, W.ple1, qn, gate, (int) T, cs);
    PF::r_narrow(P.Rb, T * D, cs);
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

// the step / position rows of T rows at pos0 and the skip word, uploaded on P.cs (host staging reused: the caller syncs before the next fill)
void rows_fill(Prompt& P, const K::QsaShapes& S, int64_t pos0, int64_t T, int n_skip) {
    for (int64_t t = 0; t < T; ++t) {
        K::qsa_step_fill(P.h_steps.data() + t * K::kStepCount, pos0 + t, S);
        for (int h = 0; h < NH; ++h) P.h_pos[(size_t) t * NH + h] = (int32_t) (pos0 + t);
        for (int h = 0; h < NKV; ++h) P.h_pos[(size_t) T * NH + (size_t) t * NKV + h] = (int32_t) (pos0 + t);
        for (int h = 0; h < IQ; ++h) P.h_pos[(size_t) T * (NH + NKV) + (size_t) t * IQ + h] = (int32_t) (pos0 + t);
    }
    const int32_t skip[4] = {n_skip, 0, 0, 0};
    CK(cudaMemcpyAsync(P.steps, P.h_steps.data(), (size_t) T * K::kStepCount * 4, cudaMemcpyHostToDevice, P.cs));
    CK(cudaMemcpyAsync(P.posb, P.h_pos.data(), (size_t) T * (NH + NKV + IQ) * 4, cudaMemcpyHostToDevice, P.cs));
    CK(cudaMemcpyAsync(P.d_skip, skip, 16, cudaMemcpyHostToDevice, P.cs));
}

// one chunk of T rows at pos0 (n_skip: the first rows' cells stay FLE's)
void run_chunk(Prompt& P, const PromptIo& io, int64_t pos0, int64_t T, int n_skip, const float* emb_host, const float* ple_host, float* logits_rows) {
    const Weights& W = *P.W;
    cudaStream_t cs = P.cs;
    const K::QsaShapes& S = io.S;
    rows_fill(P, S, pos0, T, n_skip);
    CK(cudaMemcpyAsync(P.emb, emb_host, (size_t) T * N * 4, cudaMemcpyHostToDevice, cs));
    CK(cudaStreamSynchronize(cs));   // the host rows (pageable) and the staging vectors are free again
    pmark(P, "inputs");
    PF::gr_broadcast(P.emb, P.Rb, T, cs);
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
            CK(cudaMemcpyAsync(P.ple_emb, ple_host, (size_t) T * N * 4, cudaMemcpyHostToDevice, cs));
            ple_block(P, W, io, T);
        }
        for (int half = 0; half < 2; ++half) {
            const HcHalf& H = half == 0 ? L.attn : L.ffn;
            hc_half(P, H, P.inj16[il][half], T, normed, half == 1, P.fp8 ? &P.hcf[il][half] : nullptr);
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
                const PF::HcCombine* cbp = P.comb.Dm != nullptr ? &P.comb : nullptr;
                if (P.fp8) PF::hc_read_f8(P.Rb, P.bo, P.inj, Hn.norm, P.inj16[nl][half == 0 ? 1 : 0], EPS, P.grs, P.xq8, P.xs, T, cs, cbp);
                else PF::hc_read(P.Rb, P.bo, P.inj, Hn.norm, P.inj16[nl][half == 0 ? 1 : 0], EPS, P.grs, P.xn16, nullptr, nullptr, T, cs, cbp);
                normed = true;
            } else {
                if (P.comb.Dm != nullptr) PF::moe_combine16(P.comb.Dm, P.comb.slot, P.comb.w, P.comb.shared, P.comb.sg, P.bo, T, P.comb.k, cs);
                PF::gr_write(P.Rb, P.bo, P.inj, T, cs);
            }
            P.comb = PF::HcCombine{};
        }
    }
    pmark(P, "head / widen");
    if (logits_rows != nullptr) head_rows(P, T, n_skip, logits_rows);
    PF::r_widen(P.Rb, T * D, cs);   // R as FP32 rows: the h rows and the head read them
    pmark(P, "end");
    pflush(P, T);
}

}  // namespace

const float* prompt_run(Prompt& P, const PromptIo& io, int64_t pos, int64_t T, int n_skip, const float* emb_host, const float* ple_host, const PromptOut& out) {
    CK(cudaSetDevice(P.gpu));
    P.ple_ready = out.ple_ready;
    P.ple_user = out.ple_user;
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
    while (done < T) {
        const int64_t Tc = std::min<int64_t>(P.Tmax, T - done);
        const int skip = done == 0 ? n_skip : 0;
        float* lg = out.logits_all != nullptr ? out.logits_all + (size_t) std::max<int64_t>(0, done - n_skip) * (size_t) P.W->head.n_vocab : nullptr;
        run_chunk(P, io, pos + done, Tc, skip, emb_host + done * N, ple_host + done * N, lg);
        g_ptap.on = false;   // only the first chunk
        // the h rows of this chunk's output rows (rows >= n_skip of the ubatch)
        const int64_t o0 = std::max<int64_t>(done, n_skip);   // first output row of the chunk (ubatch index)
        const int64_t no = done + Tc - o0;
        for (int d = 0; d < 2 && no > 0; ++d) {
            if (out.h_dev[d] == nullptr) continue;
            for (int64_t j = 0; j < no; ++j) P.h_hidx[j] = out.h_idx[d] ? out.h_idx[d][o0 - n_skip + j] : (int32_t) (o0 - n_skip + j);
            CK(cudaMemcpyAsync(P.d_hidx, P.h_hidx, (size_t) no * 4, cudaMemcpyHostToDevice, P.cs));
            scatter_rows_kernel<<<dim3(8, (unsigned) no), 256, 0, P.cs>>>(P.Rf + (o0 - done) * D, P.d_hidx, (char*) out.h_dev[d], out.h_ld[d], (int) no);
            CK(cudaGetLastError());
            CK(cudaStreamSynchronize(P.cs));   // the pinned index staging is reused by the next destination
        }
        last = P.Rf + (Tc - 1) * D;
        done += Tc;
    }
    ++P.n_run;
    P.n_rows += (uint64_t) T;
    if (P.prof) std::fprintf(stderr, "fle-basalt prompt call: %lld rows at position %lld\n", (long long) T, (long long) pos);
    if (P.prof && P.n_run % 8 == 0) std::fprintf(stderr, "fle-basalt %s\n", prompt_stats(P).c_str());
    return last;
}

// The MTP draft layer's prompt rows (draft context catch-up of a prompt ubatch, no outputs): e = rms(embd) enorm, h_s = rms(h_s) hnorm[s], R = eh_h h_s + eh_e e
// on every stream (Q8_0 on the int8 tensor cores), the layer's attention-half hc read, then only K / V into the draft cells and the indexer (state and rows).
void prompt_mtp_rows(Prompt& P, const MtpPromptIo& io, int64_t pos0, int64_t T, const float* emb_host, const float* const* h_rows) {
    CK(cudaSetDevice(P.gpu));
    const Layer& L = *io.L;
    const MtpNextn& nx = *io.nx;
    cudaStream_t cs = P.cs;
    if (L.t_k != kQ8_0 || L.t_v != kQ8_0 || nx.eh_e == nullptr || nx.eh_h == nullptr) throw std::runtime_error("mtp prompt: the draft layer's K / V or eh_proj is not Q8_0");
    if (P.inj16_mtp == nullptr) P.inj16_mtp = hc8_bf16_rows(L.attn.inject, HC, D, P.owned);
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
    for (int64_t done = 0; done < T;) {
        const int64_t Tc = std::min<int64_t>(P.Tmax, T - done);
        rows_fill(P, io.S, pos0 + done, Tc, 0);
        for (int64_t t = 0; t < Tc; ++t) P.h_hptr[t] = h_rows[done + t];
        CK(cudaMemcpyAsync(P.d_hptr, P.h_hptr, (size_t) Tc * sizeof(float*), cudaMemcpyHostToDevice, cs));
        CK(cudaMemcpyAsync(P.emb, emb_host + done * N, (size_t) Tc * N * 4, cudaMemcpyHostToDevice, cs));
        CK(cudaStreamSynchronize(cs));
        {
            Carve cv{P.region, P.region + P.region_bytes};
            float* hs = cv.take<float>((size_t) Tc * D);     // [4][Tc][N]
            float* hn = cv.take<float>((size_t) Tc * D);
            uint16_t* hn16 = cv.take<uint16_t>((size_t) Tc * D);
            float* yh = cv.take<float>((size_t) Tc * D);
            float* en = cv.take<float>((size_t) Tc * N);
            uint16_t* en16 = cv.take<uint16_t>((size_t) Tc * N);
            float* ye = cv.take<float>((size_t) Tc * N);
            gather_h_streams_kernel<<<dim3(8, (unsigned) Tc), 256, 0, cs>>>(P.d_hptr, hs, (int) Tc);
            CK(cudaGetLastError());
            K::native_qsa_rms_norm_weighted(P.emb, nx.enorm, en, N, (int) Tc, EPS, cs);
            for (int st = 0; st < HC; ++st)
                K::native_qsa_rms_norm_weighted(hs + (size_t) st * Tc * N, nx.hnorm + (size_t) st * N, hn + (size_t) st * Tc * N, N, (int) Tc, EPS, cs);
            PF::to_f16(en, en16, Tc * N, cs);
            PF::to_f16(hn, hn16, Tc * D, cs);
            q8(P, en16, Tc, N, {{nx.eh_e, N, ye, 0}}, PF::q8::Epilogue::Store, {nx.eh_type});
            for (int st = 0; st < HC; ++st) q8(P, hn16 + (size_t) st * Tc * N, Tc, N, {{nx.eh_h, N, yh + (size_t) st * Tc * N, 0}}, PF::q8::Epilogue::Store, {nx.eh_type});
            mtp_r_kernel<<<(unsigned) ((Tc * D + 255) / 256), 256, 0, cs>>>(yh, ye, P.Rf, (int) Tc);
            CK(cudaGetLastError());
            PF::r_narrow(P.Rb, Tc * D, cs);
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
    char b[160];
    std::snprintf(b, sizeof(b), "prompt chain: %llu ubatches, %llu rows, expert grouping on the host %.1f ms", (unsigned long long) P.n_run, (unsigned long long) P.n_rows,
                  P.ms_host_group);
    std::string s = b;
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
