// fle_weights.cu - FLE code (MIT like the rest of FLE), M2d step S1: Basalt's decode weights built from FLE's loaded tensors (see fle_weights.h).
//
// The conversions follow the M1/M2 loaders of the Basalt port (hc8 quantizer = Basalt's hc8_quant_kernel with an F16 source,
// hc_fused.cu:1706-1731 @ 07bf510c, MIT, Copyright (c) 2026 Jesús Gulfo; originated in Strata, MIT); the arithmetic is the one of
// the host references the M1 loader tests compared against, so the bytes are the same as those of the file-based loader.
#include "fle_weights.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

namespace fle_basalt {

namespace K = basalt::kernels;

const char* mem_cat_name(int c) {
    static const char* n[kMemCats] = {"hc8 (down/inject G32, up G16, int8 + f16 scales)", "router BF16", "shexp gate BF16", "ssm beta/alpha BF16",
                                      "PLE key/value BF16", "expert residence tables", "q8_1 scratch (shared expert)"};
    return c >= 0 && c < kMemCats ? n[c] : "?";
}

// ------------------------------------------------------------------ device kernels
namespace {

template <int G>
__global__ void hc8_quant_f16_kernel(const uint16_t* w, int64_t groups, int gpr, int srow, int8_t* q, uint16_t* sc) {
    const int64_t gi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= groups) return;
    float x[G], amax = 0.0f;
    for (int i = 0; i < G; ++i) {
        x[i] = __half2float(__ushort_as_half(w[gi * G + i]));
        amax = fmaxf(amax, fabsf(x[i]));
    }
    const __half h = __float2half_rn(amax / 127.0f);
    const float s = __half2float(h);
    sc[gi / gpr * srow + gi % gpr] = __half_as_ushort(h);
    for (int i = 0; i < G; ++i) {
        const float v = s > 0.0f ? fminf(fmaxf(rintf(x[i] / s), -127.0f), 127.0f) : 0.0f;
        q[gi * G + i] = (int8_t) v;
    }
}

__device__ __forceinline__ uint16_t bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);   // NaN stays NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__global__ void f32_to_bf16_kernel(const float* src, uint16_t* dst, int64_t n, unsigned long long* inexact) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float f = src[i];
    if (__float_as_uint(f) & 0xffffu) atomicAdd(inexact, 1ull);
    dst[i] = bf16_rne(f);
}

// Q8_0 rows (34 B per 32 values: f16 d, 32 int8) -> BF16 [rows][n]; value = d * (float) q (one multiply, as the host reference), then RNE
__global__ void q8_0_to_bf16_kernel(const uint8_t* src, int64_t rows, int64_t n, uint16_t* dst) {
    const int64_t nb = n / 32;
    const int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= rows * nb) return;
    const uint8_t* blk = src + bi * 34;
    uint16_t d16;
    memcpy(&d16, blk, 2);
    const float d = __half2float(__ushort_as_half(d16));
    for (int i = 0; i < 32; ++i) dst[bi * 32 + i] = bf16_rne(d * (float) (int8_t) blk[2 + i]);
}

void cuda_check(cudaError_t e, const std::string& what) {
    if (e != cudaSuccess) throw std::runtime_error(what + ": " + cudaGetErrorString(e));
}

void sync_check(const std::string& what) {
    cuda_check(cudaGetLastError(), what);
    cuda_check(cudaDeviceSynchronize(), what);
}

std::string blk(int il, const char* suffix) { return "blk." + std::to_string(il) + "." + suffix; }

}  // namespace

// ------------------------------------------------------------------ Weights
Weights::Weights(int gpu_, const fle_basalt_model_ptrs& mp) : gpu(gpu_) {
    for (int64_t i = 0; i < mp.n_tensors; ++i) {
        const fle_basalt_tensor& s = mp.tensors[i];
        if (s.name == nullptr || s.data == nullptr) continue;
        TensorRef r;
        r.data = s.data;
        r.type = s.type;
        for (int k = 0; k < 4; ++k) r.ne[k] = s.ne[k];
        r.nbytes = s.nbytes;
        t_[s.name] = r;
    }
    layers.resize(kLayers);
}

Weights::~Weights() {
    cudaSetDevice(gpu);
    for (void* p : allocs_) cudaFree(p);
}

void* Weights::dalloc(size_t bytes, MemCat c, const char* what) {
    void* p = nullptr;
    const size_t b = (bytes + 15) & ~(size_t) 15;
    cuda_check(cudaMalloc(&p, b), what);
    allocs_.push_back(p);
    mem[c] += b;
    return p;
}

const TensorRef& Weights::tensor_any(const std::string& name) const {
    auto it = t_.find(name);
    if (it == t_.end()) throw std::runtime_error("tensor missing: " + name);
    return it->second;
}

const TensorRef& Weights::tensor(const std::string& name, int type, std::initializer_list<int64_t> ne) const {
    const TensorRef& t = tensor_any(name);
    bool ok = (type < 0 || t.type == type);
    int k = 0;
    for (int64_t d : ne) ok = ok && k < 4 && t.ne[k++] == d;
    for (; k < 4; ++k) ok = ok && t.ne[k] == 1;
    if (!ok) {
        char b[256];
        std::snprintf(b, sizeof(b), "unexpected type/shape: %s type %d ne [%lld %lld %lld %lld]", name.c_str(), t.type, (long long) t.ne[0],
                      (long long) t.ne[1], (long long) t.ne[2], (long long) t.ne[3]);
        throw std::runtime_error(b);
    }
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, t.data) != cudaSuccess || a.type != cudaMemoryTypeDevice || a.device != gpu) {
        cudaGetLastError();
        throw std::runtime_error("tensor is not in device memory of GPU " + std::to_string(gpu) + ": " + name);
    }
    return t;
}

static void need_aligned(const void* p, size_t a, const std::string& name) {
    if (((uintptr_t) p) % a != 0) throw std::runtime_error("tensor not " + std::to_string(a) + "-byte aligned: " + name);
}

HcMat Weights::make_hc8(const void* f16_dev, int rows, int cols, int g, const char* what) {
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    const void* key = K::hc8_register(nullptr, rows, cols, &q, &s);
    if (key == nullptr || q == nullptr) throw std::runtime_error(std::string("hc8_register failed: ") + what);
    const int gpr = cols / g, srow = (gpr + 7) & ~7;
    cuda_check(cudaMemset(s, 0, (size_t) rows * srow * 2), what);
    const int64_t groups = (int64_t) rows * cols / g;
    const unsigned grid = (unsigned) ((groups + 255) / 256);
    if (g == 16) hc8_quant_f16_kernel<16><<<grid, 256>>>((const uint16_t*) f16_dev, groups, gpr, srow, q, s);
    else hc8_quant_f16_kernel<32><<<grid, 256>>>((const uint16_t*) f16_dev, groups, gpr, srow, q, s);
    sync_check(what);
    HcMat m;
    m.key = key;
    m.q = q;
    m.s = s;
    m.rows = rows;
    m.cols = cols;
    m.srow = srow;
    m.g = g;
    m.bytes = (size_t) rows * cols + (size_t) rows * srow * 2;
    const int8_t* lq = nullptr;
    const uint16_t* ls = nullptr;
    if (!K::hc8_lookup(key, &lq, &ls) || lq != q || ls != s) throw std::runtime_error(std::string("hc8_lookup mismatch: ") + what);
    return m;
}

const uint16_t* Weights::f32_to_bf16(const TensorRef& t, int64_t n, MemCat c, uint64_t& inexact, const char* what) {
    uint16_t* d = (uint16_t*) dalloc((size_t) n * 2, c, what);
    unsigned long long* cnt = (unsigned long long*) dalloc(8, kMemScratch, what);
    cuda_check(cudaMemset(cnt, 0, 8), what);
    f32_to_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256>>>((const float*) t.data, d, n, cnt);
    sync_check(what);
    unsigned long long h = 0;
    cuda_check(cudaMemcpy(&h, cnt, 8, cudaMemcpyDeviceToHost), what);
    inexact = h;
    return d;
}

const uint16_t* Weights::q8_0_to_bf16(const TensorRef& t, int rows, int n, MemCat c, const char* what) {
    uint16_t* d = (uint16_t*) dalloc((size_t) rows * n * 2, c, what);
    const int64_t nblk = (int64_t) rows * (n / 32);
    q8_0_to_bf16_kernel<<<(unsigned) ((nblk + 255) / 256), 256>>>((const uint8_t*) t.data, rows, n, d);
    sync_check(what);
    return d;
}

void Weights::build_hc_half(int il, bool attn, HcHalf& H) {
    const std::string p = attn ? "hc_attn_" : "hc_ffn_";
    const TensorRef& tn = tensor(blk(il, (p + "norm.weight").c_str()), kF32, {kEmbd, kHc});
    H.norm = (const float*) tn.data;
    const TensorRef& tdi = tensor(blk(il, (p + "down_inject.weight").c_str()), kF16, {kHcDim, kLr + kHc});
    H.down = make_hc8(tdi.data, kLr, kHcDim, 32, "hc down");
    H.inject = make_hc8((const uint8_t*) tdi.data + (size_t) kLr * kHcDim * 2, kHc, kHcDim, 32, "hc inject");
    const TensorRef& tup = tensor(blk(il, (p + "up.weight").c_str()), kF16, {kLr, kHcDim});
    H.up = make_hc8(tup.data, kHcDim, kLr, 16, "hc up");
}

void Weights::build_experts(int il, Experts& E) {
    const TensorRef& tg = tensor(blk(il, "ffn_gate_exps.weight"), -1, {kEmbd, kFf, kExperts});
    const TensorRef& tu = tensor(blk(il, "ffn_up_exps.weight"), -1, {kEmbd, kFf, kExperts});
    const TensorRef& td = tensor(blk(il, "ffn_down_exps.weight"), -1, {kFf, kEmbd, kExperts});
    E.gu_type = tg.type;
    E.up_type = tu.type;
    E.d_type = td.type;
    if (!K::native_expert_supported(E.gu_type, E.d_type, kEmbd, kFf, E.up_type == E.gu_type ? -1 : E.up_type))
        throw std::runtime_error("native_expert_supported says no for layer " + std::to_string(il));
    K::NativeExpertLayout L = K::native_expert_layout(E.gu_type, E.d_type, kEmbd, kFf, 0.0f, E.up_type == E.gu_type ? -1 : E.up_type);
    const uint64_t bg = tg.nbytes / kExperts, bu = tu.nbytes / kExperts, bd = td.nbytes / kExperts;
    if (bg != L.up_off || bu != L.down_off - L.up_off || bd != L.bytes - L.down_off)
        throw std::runtime_error("expert tensor strides do not match native_expert_layout (layer " + std::to_string(il) + ")");
    if (bu != bg) throw std::runtime_error("gate and up tensors differ in bytes per expert (layer " + std::to_string(il) + ")");
    need_aligned(tg.data, 16, "ffn_gate_exps");
    need_aligned(tu.data, 16, "ffn_up_exps");
    need_aligned(td.data, 16, "ffn_down_exps");
    if (bg % 16 || bd % 16) throw std::runtime_error("expert stride not a multiple of 16");
    E.gate = (const uint8_t*) tg.data;
    E.up = (const uint8_t*) tu.data;
    E.down = (const uint8_t*) td.data;
    E.g_stride = bg;
    E.u_stride = bu;
    E.d_stride = bd;
    // the stacked layout: offsets are distances from the gate tensor (modulo 2^64 when the other tensor lies below)
    L.up_off = (size_t) ((uintptr_t) E.up - (uintptr_t) E.gate);
    L.down_off = (size_t) ((uintptr_t) E.down - (uintptr_t) E.gate);
    L.g_base = (uint64_t) (uintptr_t) E.gate;
    L.g_stride = bg;
    L.d_delta = (size_t) (bd - bg);
    E.L = L;
    std::vector<int32_t> res(kExperts);
    std::vector<unsigned long long> off(kExperts);
    for (int e = 0; e < kExperts; ++e) {
        res[e] = e;
        off[e] = (unsigned long long) e * bg;
    }
    E.res = (int32_t*) dalloc(kExperts * 4, kMemExpertTables, "res");
    E.slot_off = (unsigned long long*) dalloc(kExperts * 8, kMemExpertTables, "slot_off");
    cuda_check(cudaMemcpy(E.res, res.data(), kExperts * 4, cudaMemcpyHostToDevice), "res");
    cuda_check(cudaMemcpy(E.slot_off, off.data(), kExperts * 8, cudaMemcpyHostToDevice), "slot_off");
}

void Weights::build_moe(int il, Layer& L) {
    L.router = f32_to_bf16(tensor(blk(il, "ffn_gate_inp.weight"), kF32, {kEmbd, kExperts}), (int64_t) kEmbd * kExperts, kMemRouter,
                           L.router_inexact, "router");
    L.shexp_gate = f32_to_bf16(tensor(blk(il, "ffn_gate_inp_shexp.weight"), kF32, {kEmbd}), kEmbd, kMemShexpGate, L.shexp_gate_inexact, "shexp gate");
    const TensorRef& tg = tensor(blk(il, "ffn_gate_shexp.weight"), kQ8_0, {kEmbd, kFf});
    const TensorRef& tu = tensor(blk(il, "ffn_up_shexp.weight"), kQ8_0, {kEmbd, kFf});
    const TensorRef& td = tensor(blk(il, "ffn_down_shexp.weight"), kQ8_0, {kFf, kEmbd});
    need_aligned(tg.data, 16, "ffn_gate_shexp");
    need_aligned(tu.data, 16, "ffn_up_shexp");
    need_aligned(td.data, 16, "ffn_down_shexp");
    L.shexp.gate_type = L.shexp.up_type = L.shexp.down_type = kQ8_0;
    L.shexp.gate_data = tg.data;
    L.shexp.up_data = tu.data;
    L.shexp.down_data = td.data;
    const size_t q81 = std::max(K::native_q8_1_bytes(kEmbd, 8), K::native_q8_1_bytes(kFf, 8));
    L.shexp.q8_1 = dalloc(q81, kMemScratch, "shexp q8_1 scratch");
    build_experts(il, L.experts);
}

void Weights::build_layer(int il) {
    Layer& L = layers[il];
    L.il = il;
    L.qsa = t_.count(blk(il, "attn_q.weight")) != 0;
    build_hc_half(il, true, L.attn);
    build_hc_half(il, false, L.ffn);
    if (!L.qsa) {
        const TensorRef& tq = tensor(blk(il, "attn_qkv_gate.weight"), kQ8_0, {kEmbd, 12288});
        need_aligned(tq.data, 16, "attn_qkv_gate");
        L.wq = tq.data;
        L.wz = (const uint8_t*) tq.data + (size_t) 8192 * 2176;   // rows 8192.. = z (create_merged: qkv before z)
        const TensorRef& to = tensor(blk(il, "ssm_out.weight"), kQ8_0, {4096, kEmbd});
        need_aligned(to.data, 16, "ssm_out");
        L.wo = to.data;
        const TensorRef& tba = tensor(blk(il, "ssm_beta_alpha.weight"), kQ8_0, {kEmbd, 64});
        uint16_t* d = (uint16_t*) q8_0_to_bf16(tba, 64, kEmbd, kMemBetaAlpha, "beta_alpha");
        L.w_beta = d;
        L.w_alpha = d + (size_t) 32 * kEmbd;
        L.conv_w = (const float*) tensor(blk(il, "ssm_conv1d.weight"), kF32, {4, 8192}).data;
        L.dt = (const float*) tensor(blk(il, "ssm_dt.bias"), kF32, {32}).data;
        L.ssm_a = (const float*) tensor(blk(il, "ssm_a"), kF32, {32}).data;
        L.gamma = (const float*) tensor(blk(il, "ssm_norm.weight"), kF32, {128}).data;
    } else {
        const TensorRef& tq = tensor(blk(il, "attn_q.weight"), kQ8_0, {kEmbd, 8192});
        const TensorRef& tk = tensor(blk(il, "attn_k.weight"), kQ8_0, {kEmbd, 512});
        const TensorRef& tv = tensor(blk(il, "attn_v.weight"), kQ8_0, {kEmbd, 512});
        const TensorRef& to = tensor(blk(il, "attn_output.weight"), kQ8_0, {4096, kEmbd});
        need_aligned(tq.data, 16, "attn_q");
        need_aligned(tk.data, 16, "attn_k");
        need_aligned(tv.data, 16, "attn_v");
        need_aligned(to.data, 16, "attn_output");
        L.wq = tq.data;
        L.wk = tk.data;
        L.wv = tv.data;
        L.wo = to.data;
        L.q_norm = (const float*) tensor(blk(il, "attn_q_norm.weight"), kF32, {256}).data;
        L.k_norm = (const float*) tensor(blk(il, "attn_k_norm.weight"), kF32, {256}).data;
        L.iq_proj = (const uint16_t*) tensor(blk(il, "indexer.q_proj.weight"), kBF16, {kEmbd, 512}).data;
        L.ik_proj = (const uint16_t*) tensor(blk(il, "indexer.k_proj.weight"), kBF16, {kEmbd, 128}).data;
        L.iq_norm = (const float*) tensor(blk(il, "indexer.q_norm.weight"), kF32, {128}).data;
        L.ik_norm = (const float*) tensor(blk(il, "indexer.k_norm.weight"), kF32, {128}).data;
    }
    build_moe(il, L);
}

void Weights::build_head() {
    head.hc.norm = (const float*) tensor("output_hc_norm.weight", kF32, {kEmbd, kHc}).data;
    head.hc.down = make_hc8(tensor("output_hc_down.weight", kF16, {kHcDim, kLr}).data, kLr, kHcDim, 32, "output_hc down");
    head.hc.up = make_hc8(tensor("output_hc_up.weight", kF16, {kLr, kHcDim}).data, kHcDim, kLr, 16, "output_hc up");
    const TensorRef& to = tensor("output.weight", kQ8_0, {kEmbd, 248320});
    need_aligned(to.data, 16, "output.weight");
    head.w = to.data;
    // FLE keeps token_embd on the host (CPU lookup): then Basalt gets FLE's embedding rows as input in S2; here only the host pointer is kept
    const TensorRef& te = tensor_any("token_embd.weight");
    if (te.type != kQ8_0 || te.ne[0] != kEmbd || te.ne[1] != 248320) throw std::runtime_error("unexpected token_embd shape/type");
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, te.data) == cudaSuccess && a.type == cudaMemoryTypeDevice && a.device == gpu) head.embd = te.data;
    else {
        cudaGetLastError();
        head.embd_host = te.data;
    }
}

void Weights::build_ple(int il) {
    ple1.key_bf16 = q8_0_to_bf16(tensor(blk(il, "ple_key.weight"), kQ8_0, {kEmbd, 8192}), 8192, kEmbd, kMemPle, "ple_key");
    ple1.value_bf16 = q8_0_to_bf16(tensor(blk(il, "ple_value.weight"), kQ8_0, {kEmbd, kEmbd}), kEmbd, kEmbd, kMemPle, "ple_value");
    ple1.conv1d_f16 = (const uint16_t*) tensor(blk(il, "ple_conv1d.weight"), kF16, {4, 1, 8192}).data;
    ple1.norm_key = (const float*) tensor(blk(il, "ple_norm_key.weight"), kF32, {kEmbd, kHc}).data;
    ple1.norm_query = (const float*) tensor(blk(il, "ple_norm_query.weight"), kF32, {kEmbd, kHc}).data;
    ple1.norm_conv = (const float*) tensor(blk(il, "ple_norm_conv.weight"), kF32, {kEmbd, kHc}).data;
}

void Weights::build(int il0, int il1, bool with_head, bool with_ple) {
    cuda_check(cudaSetDevice(gpu), "cudaSetDevice");
    const size_t hc8_before = K::hc8_bytes();
    for (int il = il0; il < il1; ++il) build_layer(il);
    if (with_head) build_head();
    if (with_ple && t_.count(blk(1, "ple_key.weight"))) build_ple(1);
    hc8_bytes_total = K::hc8_bytes() - hc8_before;
    mem[kMemHc8] = hc8_bytes_total;
}

std::string Weights::report() const {
    std::ostringstream o;
    uint64_t total = 0;
    char b[200];
    const double mib = 1048576.0;
    // planned values: M2D-ENTWURF.md 3.2 (hc8 359, router 40, shexp gate 0.2, beta/alpha 7.5, PLE 40)
    static const double plan[kMemCats] = {359.0, 40.0, 0.2, 7.5, 40.0, -1.0, -1.0};
    for (int c = 0; c < kMemCats; ++c) {
        total += mem[c];
        if (plan[c] >= 0) std::snprintf(b, sizeof(b), "  %-52s %9.2f MiB   (Entwurf 3.2: %.1f)\n", mem_cat_name(c), mem[c] / mib, plan[c]);
        else std::snprintf(b, sizeof(b), "  %-52s %9.2f MiB\n", mem_cat_name(c), mem[c] / mib);
        o << b;
    }
    std::snprintf(b, sizeof(b), "  %-52s %9.2f MiB\n", "total allocated by the weight builder", total / mib);
    o << b;
    int ne = 0;
    for (const Layer& L : layers) if (L.il >= 0) ++ne;
    std::snprintf(b, sizeof(b), "  layers built: %d, in place (no copy): dense Q8_0/F32/BF16 tensors, token_embd, output, routed experts (stacked)\n", ne);
    o << b;
    uint64_t inx_r = 0, inx_s = 0;
    for (const Layer& L : layers) if (L.il >= 0) { inx_r += L.router_inexact; inx_s += L.shexp_gate_inexact; }
    std::snprintf(b, sizeof(b), "  router F32 values not BF16-exact: %llu, shexp gate: %llu (0 = lossless)\n", (unsigned long long) inx_r, (unsigned long long) inx_s);
    o << b;
    return o.str();
}

}  // namespace fle_basalt
