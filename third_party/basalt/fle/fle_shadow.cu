// fle_shadow.cu - FLE code (MIT like the rest of FLE), M2d step S2a: shadow mode of the Basalt decode path.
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

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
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
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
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
#include "basalt/models/qwen4exp/shape.hpp"

#define FLE_BASALT_EXPORT extern "C" __attribute__((visibility("default")))

namespace K = basalt::kernels;
using namespace fle_basalt;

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
};

struct Shadow {
    int gpu = 0;
    int64_t max_cells = 0, n_pages = 0, max_blocks = 0, cap = 0;
    const Weights* W = nullptr;
    K::QsaShapes S;
    cudaStream_t cs = nullptr, qs[3] = {}, side = nullptr;
    cudaEvent_t qev[5] = {}, ev_pair = nullptr, ev_join = nullptr;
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
    int cur_pos = 0;               // position of the running step
    const void* dev_checked = nullptr;   // the last logits_dev pointer that was checked to be device memory of this GPU
    std::vector<int32_t> hs, hp;   // step rows (host, reused)

    ~Shadow() {
        cudaSetDevice(gpu);
        auto fr = [](void* p) { if (p) cudaFree(p); };
        fr(gdn); fr(raw32); fr(dummy);
        for (auto& x : q) { fr(x.k_q); fr(x.v_q); fr(x.k_scale); fr(x.v_scale); fr(x.page_table); fr(x.idx_tail); fr(x.idx_dead); fr(x.idx_pooled); fr(x.idx_block_pos); }
        for (void* p : {(void*) R, (void*) inj, (void*) inj2, (void*) inj3, (void*) mixed, (void*) mixed2, (void*) mixed3, (void*) lo, (void*) rs, (void*) xn, (void*) bo,
                        (void*) z, (void*) logits, (void*) sh_g, (void*) wts, (void*) parts, (void*) shared, (void*) moe_out, (void*) sh_gate, (void*) sh_up, (void*) qkv,
                        (void*) hh, (void*) gate, (void*) beta, xq, nat_xq, scratch, (void*) ids, (void*) plan, (void*) plan_err, (void*) qfull, (void*) qcur, (void*) kcur,
                        (void*) vcur, (void*) idx_raw, (void*) qidx, (void*) scores, (void*) attn, (void*) attn32, (void*) attn_scratch, (void*) tail_snap, (void*) sel,
                        (void*) step, (void*) pos, (void*) emb, (void*) ple_emb, (void*) ple_hist, (void*) ple_key, (void*) ple_value, (void*) ple_gate, (void*) ple_gated,
                        (void*) ple_norm, (void*) ple_conv, ple_scratch, (void*) head_mixed, (void*) head_logits, (void*) zero, (void*) ple_snap, (void*) ple_win})
            fr(p);
        for (cudaStream_t s : {cs, qs[0], qs[1], qs[2], side}) if (s) cudaStreamDestroy(s);
        for (cudaEvent_t e : {qev[0], qev[1], qev[2], qev[3], qev[4], ev_pair, ev_join}) if (e) cudaEventDestroy(e);
    }
};

void shadow_free(Shadow* s) { delete s; }

}  // namespace fle_basalt

namespace {

Shadow* make_shadow(fle_basalt_ctx* ctx) {
    std::unique_ptr<Shadow> up(new Shadow());
    Shadow& s = *up;
    s.gpu = ctx->gpu;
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
    s.explicit_apply = std::getenv("FLE_BASALT_EXPLICIT") != nullptr && std::strcmp(std::getenv("FLE_BASALT_EXPLICIT"), "0") != 0;

    K::QsaShapes& Sh = s.S;
    Sh.n_head = NH; Sh.n_head_kv = NKV; Sh.head_dim = HD; Sh.n_rot = 64; Sh.idx_n_head = IQ; Sh.idx_dim = ID; Sh.idx_block = 4; Sh.idx_top_k = 2048; Sh.page_size = 4;
    int lo_prio = 0, hi_prio = 0;
    CK(cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio));
    CK(cudaStreamCreateWithPriority(&s.cs, cudaStreamNonBlocking, hi_prio));
    for (auto& q : s.qs) CK(cudaStreamCreateWithPriority(&q, cudaStreamNonBlocking, hi_prio));
    CK(cudaStreamCreateWithPriority(&s.side, cudaStreamNonBlocking, hi_prio));
    for (auto& e : s.qev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&s.ev_pair, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&s.ev_join, cudaEventDisableTiming));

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
    s.nat_xq = dalloc_zero<uint8_t>((size_t) (N / 32) * 36 * MT);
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
        st.k_q = dalloc_zero<int8_t>((size_t) s.max_cells * NKV * HD); st.v_q = dalloc_zero<int8_t>((size_t) s.max_cells * NKV * HD);
        st.k_scale = dalloc_zero<uint16_t>((size_t) s.max_cells * NKV * 4); st.v_scale = dalloc_zero<uint16_t>((size_t) s.max_cells * NKV * 4);
        st.page_table = dalloc_zero<int32_t>(s.n_pages);
        CK(cudaMemcpy(st.page_table, pt.data(), pt.size() * 4, cudaMemcpyHostToDevice));
        st.idx_tail = dalloc_zero<float>(3 * ID); st.idx_dead = dalloc_zero<float>(ID);
        st.idx_pooled = dalloc_zero<float>((size_t) (s.max_cells / 4 + 2) * ID); st.idx_block_pos = dalloc_zero<int32_t>(4);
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
    h.n_embd = N; h.T = 1; h.R = c.R; h.R_out = c.R; h.apply = true; h.bo_prev = c.moe_out; h.inj_prev = c.inj2;
    h.w_norm = W.norm;
    h.w_down = (const uint16_t*) W.down.key; h.w_up = (const uint16_t*) W.up.key; h.w_inject = (const uint16_t*) W.inject.key;
    h.eps = EPS; h.lo = c.lo; h.rs = c.rs; h.inject_out = c.inj3; h.mixed = c.mixed3; h.xn = c.xn;
    K::hc_fused_read(h, c.cs);
}

void gdn_mid(Shadow& c, const Layer& L, int il) {
    K::MidChainArgs ma;
    ma.T = 1; ma.xq = c.xq; ma.wq = L.wq; ma.wz = L.wz; ma.wo = L.wo;
    ma.type_q = ma.type_z = ma.type_o = kQ8_0;
    K::DecRecArgs& ra = ma.rec;
    ra.state = c.gdn + GDN_FLOATS * c.gi[il]; ra.qkv = c.qkv; ra.conv_w = L.conv_w; ra.x = c.mixed;
    ra.w_alpha = L.w_alpha; ra.w_beta = L.w_beta; ra.dt = L.dt; ra.ssm_a = L.ssm_a; ra.z = c.z; ra.gamma = L.gamma;
    ra.h = c.hh; ra.gate = c.gate; ra.beta = c.beta; ra.yq = c.xq;
    ra.C = C; ra.n_embd = N; ra.h_k = HK; ra.h_v = HV; ra.eps = EPS; ra.gate_act = K::GdnGate::Sigmoid;
    ma.bo = c.bo; ma.out = K::mid_chain_out_exact(kQ8_0, L.wo, ZV, N); ma.in_place = true; ma.ord = 0;
    K::mid_chain(ma, c.cs);
    if (!ma.out) {
        if (K::dense_tc_supported(kQ8_0, ZV, N, L.wo)) K::dense_tc(kQ8_0, L.wo, c.xq, c.bo, ZV, N, 1, c.cs);
        else K::native_mmvq(kQ8_0, L.wo, c.xq, c.bo, ZV, N, 1, c.cs);
    }
}

void qsa_mid(Shadow& c, const Layer& QA, int il) {
    const int T = 1;
    const K::QsaShapes& S = c.S;
    const K::RopeScaling& rs_ = K::rope_scaling();
    const Qst& st = c.q[il];
    cudaStream_t cs = c.cs;
    CK(cudaEventRecord(c.qev[0], cs));
    for (cudaStream_t q : c.qs) CK(cudaStreamWaitEvent(q, c.qev[0], 0));
    K::bf16_gemv_fp32_mmvf_multi(c.mixed, N, QA.iq_proj, c.qidx, IQ * ID, N, IQ * ID, T, c.qs[1]);
    {
        K::QsaDecQPost qi;
        qi.q_full = c.qfull; qi.qcur = c.qcur; qi.pos_q = c.pos; qi.q_norm = QA.q_norm; qi.q_idx = c.qidx;
        qi.pos_i = c.pos + MT * (NH + NKV); qi.idx_q_norm = QA.iq_norm; qi.eps = EPS; qi.rot = false; qi.part = 2;
        K::qsa_dec_q_post(qi, T, S, rs_, c.qs[1]);
    }
    CK(cudaEventRecord(c.qev[4], c.qs[1]));
    dense_proj(32, kQ8_0, QA.wv, c.xq, c.vcur, N, NKV * HD, T, c.qs[1]);
    CK(cudaEventRecord(c.qev[1], c.qs[1]));
    auto kv_args = [&]() {
        K::QsaDecKvPost kp;
        kp.kcur = c.kcur; kp.vcur = c.vcur; kp.pos_k = c.pos + MT * NH; kp.k_norm = QA.k_norm; kp.steps = c.step;
        kp.k_q = st.k_q; kp.v_q = st.v_q; kp.k_scale = st.k_scale; kp.v_scale = st.v_scale; kp.page_table = st.page_table;
        kp.idx_raw = c.idx_raw; kp.idx_k_norm = QA.ik_norm;
        kp.tail = st.idx_tail; kp.dead = st.idx_dead; kp.pooled = st.idx_pooled; kp.pooled_stride = ID;
        kp.block_pos = st.idx_block_pos; kp.tail_snap = c.tail_snap;
        kp.max_cells = (int) c.max_cells; kp.eps = EPS;
        return kp;
    };
    K::bf16_gemv_fp32_mmvf_multi(c.mixed, N, QA.ik_proj, c.idx_raw, ID, N, ID, T, c.qs[2]);
    {
        K::QsaDecKvPost ia = kv_args();
        ia.part = 2;
        K::qsa_dec_kv_post(ia, T, S, rs_, c.qs[2]);
    }
    CK(cudaStreamWaitEvent(c.qs[2], c.qev[4], 0));
    K::qsa_block_scores(st.idx_pooled, (int64_t) ID, st.idx_dead, c.qidx, c.step, T, c.max_blocks, S, c.scores, c.qs[2], -1, true);
    K::qsa_block_topk(c.scores, c.step, T, c.max_blocks, c.cap, S, c.sel, c.qs[2]);
    CK(cudaEventRecord(c.qev[2], c.qs[2]));
    dense_proj(32, kQ8_0, QA.wk, c.xq, c.kcur, N, NKV * HD, T, c.qs[0]);
    CK(cudaStreamWaitEvent(c.qs[0], c.qev[1], 0));
    {
        K::QsaDecKvPost ka = kv_args();
        ka.part = 1;
        K::qsa_dec_kv_post(ka, T, S, rs_, c.qs[0]);
    }
    CK(cudaEventRecord(c.qev[3], c.qs[0]));
    dense_proj(8, kQ8_0, QA.wq, c.xq, c.qfull, N, NH * 2 * HD, T, cs);
    {
        K::QsaDecQPost qp;
        qp.q_full = c.qfull; qp.qcur = c.qcur; qp.pos_q = c.pos; qp.q_norm = QA.q_norm; qp.q_idx = c.qidx;
        qp.pos_i = c.pos + MT * (NH + NKV); qp.idx_q_norm = QA.iq_norm; qp.eps = EPS; qp.rot = false; qp.part = 1;
        K::qsa_dec_q_post(qp, T, S, rs_, cs);
    }
    CK(cudaStreamWaitEvent(cs, c.qev[3], 0));
    CK(cudaStreamWaitEvent(cs, c.qev[2], 0));
    if (c.dbl) {   // S2b: FLE's cells at the cell index = position get this token's f16 K/V, raw indexer key and (block closes) pooled key
        const size_t pos = (size_t) c.cur_pos;
        kv_cell_write_kernel<<<2, 256, 0, cs>>>(c.kcur, c.vcur, (__half*) ((char*) c.fc.k[il] + pos * (size_t) c.fc.kv_row_bytes),
                                                (__half*) ((char*) c.fc.v[il] + pos * (size_t) c.fc.kv_row_bytes));
        const float* pooled = (pos % 4 == 3) ? st.idx_pooled + (pos / 4) * (size_t) ID : nullptr;
        idx_cell_write_kernel<<<1, ID, 0, cs>>>(c.idx_raw, pooled, (__half*) ((char*) c.fc.idx[il] + pos * (size_t) c.fc.idx_row_bytes));
        CK(cudaGetLastError());
    }
    {
        K::QsaAttnPools pools;
        pools.page_table = st.page_table;
        pools.k_q = st.k_q; pools.v_q = st.v_q; pools.k_scale = st.k_scale; pools.v_scale = st.v_scale;
        K::qsa_dec_attn(c.qcur, pools, c.sel, c.step, c.cap, S, c.attn_scratch, c.attn, T, cs, c.qfull, c.attn32, c.xq, nullptr);
    }
    dense_proj(16, kQ8_0, QA.wo, c.xq, c.bo, NH * HD, N, T, cs);
}

void ffn_part(Shadow& c, const Layer& L, bool combine) {
    cudaStream_t cs = c.cs;
    {
        K::HcFusedArgs h;
        h.n_embd = N; h.T = 1; h.R = c.R; h.R_out = c.R; h.apply = true;
        h.bo_prev = c.bo; h.inj_prev = c.inj;
        h.w_norm = L.ffn.norm;
        h.w_down = (const uint16_t*) L.ffn.down.key; h.w_up = (const uint16_t*) L.ffn.up.key; h.w_inject = (const uint16_t*) L.ffn.inject.key;
        h.eps = EPS; h.lo = c.lo; h.rs = c.rs; h.inject_out = c.inj2; h.mixed = c.mixed2; h.xn = c.xn;
        h.next_early = false;
        K::hc_fused_read(h, cs);
    }
    K::bf16_gemv_fp32_mmvf_pair(c.mixed2, N, L.router, c.logits, NE, NE, L.shexp_gate, c.sh_g, 1, 1, N, 1, cs);
    CK(cudaEventRecord(c.ev_pair, cs));
    {
        K::ResidentPlanArgs pa;
        pa.res = L.experts.res; pa.n_expert = NE; pa.cache_base = L.experts.gate; pa.slot_off = L.experts.slot_off;
        pa.blob = (long long) L.experts.g_stride; pa.plan = c.plan; pa.capx = c.capx; pa.plan_err = c.plan_err;
        K::native_router_plan(c.logits, c.ids, c.wts, 1, NE, KT, true, pa, cs);
    }
    CK(cudaStreamWaitEvent(c.side, c.ev_pair, 0));
    K::shared_expert_multi(1, c.mixed2, L.shexp, nullptr, c.sh_gate, c.sh_up, c.sh_g, c.shared, N, 512, c.side, nullptr);
    CK(cudaEventRecord(c.ev_join, c.side));
    K::quantize_q8_1_rows(c.mixed2, 1, N, c.nat_xq, cs);
    {
        const int32_t* p_counts = c.plan;
        const int32_t* p_start = c.plan + 4;
        const int32_t* p_dst = p_start + c.capx + 1;
        const int32_t* p_tok = p_dst + c.capx;
        const unsigned long long* p_ptr = (const unsigned long long*) (c.plan + c.ptr_off);
        K::native_expert_grouped(L.experts.L, p_ptr, p_start, p_counts, p_dst, p_tok, KT, KT, c.nat_xq, c.scratch, c.parts, cs, 0);
    }
    CK(cudaStreamWaitEvent(cs, c.ev_join, 0));
    if (combine) K::native_moe_combine_multi(c.parts, c.wts, c.shared, c.moe_out, N, KT, 1, cs);
}

void run_step(Shadow& c) {
    const Weights& W = *c.W;
    cudaStream_t cs = c.cs;
    K::broadcast_streams(c.emb, c.R, N, HC, 1, cs);
    bool pending = false;
    for (int il = 0; il < NL; ++il) {
        const Layer& L = W.layers[il];
        if (il == 1) {   // PLE on R after layer 0 (explicit apply), the result replaces R
            if (pending) { apply_pending(c, W.layers[0].attn); pending = false; }
            K::PleOut po;
            po.gate = c.ple_gate; po.gated = c.ple_gated; po.normalized = c.ple_norm; po.conv = c.ple_conv; po.result = c.R;
            po.key = c.ple_key; po.value = c.ple_value;
            K::ple_block(c.ple_emb, c.R, c.ple_hist, W.ple1, po, c.ple_scratch, cs);
            K::ple_history_advance(c.ple_hist, c.ple_norm, cs);
        }
        {
            K::HcFusedArgs h;
            h.n_embd = N; h.T = 1; h.R = c.R; h.R_out = c.R; h.apply = pending;
            h.bo_prev = c.moe_out; h.inj_prev = c.inj2;
            if (pending && !c.explicit_apply) { h.c_parts = c.parts; h.c_w = c.wts; h.c_shared = c.shared; h.c_k = KT; }
            h.w_norm = L.attn.norm;
            h.w_down = (const uint16_t*) L.attn.down.key; h.w_up = (const uint16_t*) L.attn.up.key; h.w_inject = (const uint16_t*) L.attn.inject.key;
            h.eps = EPS; h.lo = c.lo; h.rs = c.rs; h.inject_out = c.inj; h.mixed = c.mixed; h.xn = c.xn; h.xq = c.xq;
            h.next_early = false;
            K::hc_fused_read(h, cs);
        }
        pending = false;
        if (L.qsa) qsa_mid(c, L, il);
        else gdn_mid(c, L, il);
        const bool combine = c.explicit_apply || il == 0;   // T = 1: the next read forms the combine from the parts (c_parts)
        ffn_part(c, L, combine);
        pending = true;
        if (c.explicit_apply) { apply_pending(c, L.attn); pending = false; }
    }
    {
        K::HcFusedArgs h;
        h.n_embd = N; h.T = 1; h.R = c.R; h.R_out = c.R; h.apply = pending; h.bo_prev = c.moe_out; h.inj_prev = c.inj2;
        if (pending) { h.c_parts = c.parts; h.c_w = c.wts; h.c_shared = c.shared; h.c_k = KT; }
        h.w_norm = W.head.hc.norm;
        h.w_down = (const uint16_t*) W.head.hc.down.key; h.w_up = (const uint16_t*) W.head.hc.up.key;
        h.eps = EPS; h.lo = c.lo; h.rs = c.rs; h.mixed = c.head_mixed; h.xn = c.xn;
        K::hc_fused_read(h, cs);
    }
    K::native_quantize_q8_1(c.head_mixed, c.xq, N, 1, cs);
    K::native_mmvq(kQ8_0, W.head.w, c.xq, c.head_logits, N, VOCAB, 1, cs);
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

FLE_BASALT_EXPORT int fle_basalt_shadow_handover(fle_basalt_ctx* ctx, const fle_basalt_cells* cells) {
    if (ctx == nullptr || ctx->w == nullptr || cells == nullptr || cells->pos < 0) return FLE_BASALT_E_ARG;
    try {
        if (ctx->sh == nullptr) {
            size_t f0 = 0, f1 = 0, tot = 0;
            CK(cudaSetDevice(ctx->gpu));
            cudaMemGetInfo(&f0, &tot);
            ctx->sh = make_shadow(ctx);
            cudaMemGetInfo(&f1, &tot);
            std::fprintf(stderr, "fle-basalt: arena and window buffers for %lld cells: %.1f MiB device memory\n", (long long) ctx->n_cells, ((double) f0 - (double) f1) / 1048576.0);
        }
        Shadow& s = *ctx->sh;
        CK(cudaSetDevice(s.gpu));
        if (cells->pos + 1 > s.max_cells) return fail("handover: position " + std::to_string(cells->pos) + " exceeds the arena (" + std::to_string(s.max_cells) + " cells)");
        if (cells->pos > 0 && cells->kv_row_bytes != (int64_t) NKV * HD * 2) return fail("handover: K/V cell rows are not 1024 bytes");
        const double t0 = now_ms();
        const int pos = cells->pos;
        const Weights& W = *s.W;
        for (int il = 0; il < NL; ++il) {
            if (!W.layers[il].qsa) {
                if (cells->s[il] == nullptr || cells->r[il] == nullptr) return fail("handover: GDN row missing, layer " + std::to_string(il));
                float* st = s.gdn + GDN_FLOATS * s.gi[il];
                k_gdn_transpose((const float*) cells->s[il], st, s.cs);
                CK(cudaMemcpyAsync(st + GDN_S_FLOATS, cells->r[il], (size_t) C * 3 * 4, cudaMemcpyDeviceToDevice, s.cs));
            } else {
                if (cells->k[il] == nullptr || cells->v[il] == nullptr || cells->idx[il] == nullptr) return fail("handover: QSA cells missing, layer " + std::to_string(il));
                Qst& q = s.q[il];
                k_kv_to_q8(cells->k[il], cells->v[il], pos, q.k_q, q.v_q, q.k_scale, q.v_scale, q.page_table, s.cs);
                // indexer state is rebuilt from the raw keys of cells 0..pos-1
                CK(cudaMemsetAsync(q.idx_tail, 0, 3 * ID * 4, s.cs));
                CK(cudaMemsetAsync(q.idx_dead, 0, ID * 4, s.cs));
                CK(cudaMemsetAsync(q.idx_pooled, 0, (size_t) (s.max_cells / 4 + 2) * ID * 4, s.cs));
                CK(cudaMemsetAsync(q.idx_block_pos, 0, 16, s.cs));
                if (pos > 0) {
                    k_idx_raw(cells->idx[il], cells->idx_row_bytes / 2, s.raw32, pos, s.cs);
                    const K::QsaIndexerBuffers ib{q.idx_tail, q.idx_dead, q.idx_pooled, ID, q.idx_block_pos};
                    K::native_qsa_indexer_append_batch(s.raw32, pos, 0, 0, W.layers[il].ik_norm, EPS, ib, s.S, s.max_cells, K::rope_scaling(), s.cs);
                }
            }
        }
        if (cells->ple_hist == nullptr) return fail("handover: PLE history missing");
        CK(cudaMemcpyAsync(s.ple_hist, cells->ple_hist, PLE_HIST_FLOATS * 4, cudaMemcpyDeviceToDevice, s.cs));
        CK(cudaStreamSynchronize(s.cs));
        CK(cudaGetLastError());
        s.valid_pos = pos;
        s.fc = *cells;
        ++s.n_handover;
        s.ms_handover += now_ms() - t0;
        if (pos >= 8 && std::getenv("FLE_BASALT_CHECKPOOL") != nullptr && s.n_handover <= 3) pool_diag(s, *cells, pos);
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
        if (a->pos != s.valid_pos) return fail("step: the arena holds the state for position " + std::to_string(s.valid_pos) + ", not " + std::to_string(a->pos));
        if (a->n_vocab != VOCAB) return fail("step: n_vocab " + std::to_string(a->n_vocab) + " != 248320");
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
        s.dbl = replace;
        s.cur_pos = a->pos;
        run_step(s);
        s.dbl = false;
        if (replace && a->logits_dev != nullptr) CK(cudaMemcpyAsync(a->logits_dev, s.head_logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToDevice, s.cs));
        else if (a->logits != nullptr) CK(cudaMemcpyAsync(a->logits, s.head_logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost, s.cs));
        CK(cudaStreamSynchronize(s.cs));
        CK(cudaGetLastError());
        uint32_t perr = 0;
        CK(cudaMemcpy(&perr, s.plan_err, 4, cudaMemcpyDeviceToHost));
        a->plan_err = (int32_t) perr;
        if (replace && s.n_step < 3 && std::getenv("FLE_BASALT_CHECKKV") != nullptr) {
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
        if (s.valid_pos < 0) return fail("write-back: the arena holds no state");
        const double t0 = now_ms();
        const Weights& W = *s.W;
        for (int il = 0; il < NL; ++il) {
            if (W.layers[il].qsa) continue;
            if (cells->s[il] == nullptr || cells->r[il] == nullptr) return fail("write-back: GDN row missing, layer " + std::to_string(il));
            const float* st = s.gdn + GDN_FLOATS * s.gi[il];
            k_gdn_untranspose(st, (float*) cells->s[il], s.cs);
            CK(cudaMemcpyAsync((void*) cells->r[il], st + GDN_S_FLOATS, (size_t) C * 3 * 4, cudaMemcpyDeviceToDevice, s.cs));
        }
        if (cells->ple_hist == nullptr) return fail("write-back: PLE history missing");
        CK(cudaMemcpyAsync((void*) cells->ple_hist, s.ple_hist, PLE_HIST_FLOATS * 4, cudaMemcpyDeviceToDevice, s.cs));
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

FLE_BASALT_EXPORT int fle_basalt_shadow_stats(fle_basalt_ctx* ctx, char* buf, size_t n) {
    if (ctx == nullptr || buf == nullptr || n == 0) return FLE_BASALT_E_ARG;
    if (ctx->sh == nullptr) { std::snprintf(buf, n, "shadow: no handover yet"); return FLE_BASALT_OK; }
    const Shadow& s = *ctx->sh;
    std::snprintf(buf, n, "arena: %lld cells, %llu handovers (mean %.2f ms), %llu steps (mean %.2f ms), %llu write-backs (mean %.2f ms), %s apply", (long long) s.max_cells,
                  (unsigned long long) s.n_handover, s.n_handover ? s.ms_handover / s.n_handover : 0.0, (unsigned long long) s.n_step,
                  s.n_step ? s.ms_step / s.n_step : 0.0, (unsigned long long) s.n_writeback, s.n_writeback ? s.ms_writeback / s.n_writeback : 0.0,
                  s.explicit_apply ? "explicit" : "fused");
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
            float* d_out = dalloc_zero<float>(want.size());
            k_idx_raw(d_in, 256, d_out, n, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(got.data(), want.data(), got.size() * 4) != 0) ++bad;
            cudaFree(d_in); cudaFree(d_out);
        }
        CK(cudaGetLastError());
        cudaStreamDestroy(st);
        say("handover kernels (GDN transposition and back, K/V f16->int8-64, indexer raw keys): %s", bad ? "FAILED" : "bit-exact against the host references");
        return bad ? FLE_BASALT_E_SELFTEST : FLE_BASALT_OK;
    } catch (const std::exception& e) {
        say("check_handover: %s", e.what());
        return FLE_BASALT_E_CUDA;
    }
}
