// fle_weights.cu - FLE code (MIT like the rest of FLE), M2d step S1: Basalt's decode weights built from FLE's loaded tensors (see fle_weights.h).
//
// The conversions follow the M1/M2 loaders of the Basalt port (hc8 quantizer = Basalt's hc8_quant_kernel with an F16 source,
// hc_fused.cu:1706-1731 @ 07bf510c, MIT, Copyright (c) 2026 Jesús Gulfo; originated in Strata, MIT); the arithmetic is the one of
// the host references the M1 loader tests compared against, so the bytes are the same as those of the file-based loader.
#include "fle_weights.h"
#include "fle_dense_i8.h"   // FLE_BASALT_DENSE_I8

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

namespace fle_basalt {

namespace K = basalt::kernels;

const char* mem_cat_name(int c) {
    static const char* n[kMemCats] = {"hc8 (down/inject G32, up G16, int8 + f16 scales)", "router BF16", "shexp gate BF16", "ssm beta/alpha BF16",
                                      "PLE key/value BF16", "expert residence tables", "q8_1 scratch (shared expert)", "MTP eh_proj halves (V2)"};
    return c >= 0 && c < kMemCats ? n[c] : "?";
}

const char* type_name(int t) {
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 40: return "NVFP4";
        case 42: return "Q2_0";
        default: {
            static thread_local char b[24];
            std::snprintf(b, sizeof(b), "type %d", t);
            return b;
        }
    }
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

// P3: the same quantizer on BF16 weights (output_hc_* of a quant that keeps them BF16): only the read differs
template <int G>
__global__ void hc8_quant_bf16_kernel(const uint16_t* w, int64_t groups, int gpr, int srow, int8_t* q, uint16_t* sc) {
    const int64_t gi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= groups) return;
    float x[G], amax = 0.0f;
    for (int i = 0; i < G; ++i) {
        x[i] = __uint_as_float((uint32_t) w[gi * G + i] << 16);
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

// P3: BF16 -> F16 (ple_conv1d: the PLE kernel reads F16); counts the values F16 does not hold exactly
__global__ void bf16_to_f16_kernel(const uint16_t* src, uint16_t* dst, int64_t n, unsigned long long* inexact) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float f = __uint_as_float((uint32_t) src[i] << 16);
    const __half h = __float2half_rn(f);
    if (__half2float(h) != f) atomicAdd(inexact, 1ull);
    dst[i] = __half_as_ushort(h);
}

// V2: Q8_0 rows (cols / 32 blocks of 34 B: f16 d, 32 int8) -> hc8 codes [rows][cols] and f16 scales [rows][srow].  G = 32: the block's scale, G = 16: the
// block's scale for both halves.  The codes are taken over unchanged: q * d is the same value as the Q8_0 element (lossless; requantizing the dequantized
// values with the hc8 rule would give the same codes except where |q| = 127 is not reached).
__global__ void hc8_from_q8_0_kernel(const uint8_t* src, int64_t rows, int cols, int g, int srow, int8_t* q, uint16_t* sc) {
    const int nb = cols / 32;
    const int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= rows * nb) return;
    const int64_t r = bi / nb;
    const int b = (int) (bi % nb);
    const uint8_t* blk = src + bi * 34;
    uint16_t d;
    memcpy(&d, blk, 2);
    for (int i = 0; i < 32; ++i) q[r * cols + (int64_t) b * 32 + i] = (int8_t) blk[2 + i];
    if (g == 32) {
        sc[r * srow + b] = d;
    } else {
        sc[r * srow + 2 * b] = d;
        sc[r * srow + 2 * b + 1] = d;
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

// Q6_K rows (210 B per 256 values: ql[128], qh[64], int8 scales[16], f16 d) -> BF16 [rows][n], in the order and arithmetic of ggml's
// dequantize_row_q6_K (value = d * scale * q, left to right in float), then RNE. One thread per 256-value block.
__global__ void q6_k_to_bf16_kernel(const uint8_t* src, int64_t rows, int64_t n, uint16_t* dst) {
    const int64_t nb = n / 256;
    const int64_t bi = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= rows * nb) return;
    const uint8_t* b = src + bi * 210;
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*) (b + 192);
    uint16_t d16;
    memcpy(&d16, b + 208, 2);
    const float d = __half2float(__ushort_as_half(d16));
    uint16_t* y = dst + bi * 256;
    for (int h = 0; h < 2; ++h) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t) ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = bf16_rne(d * sc[is + 0] * q1);
            y[l + 32] = bf16_rne(d * sc[is + 2] * q2);
            y[l + 64] = bf16_rne(d * sc[is + 4] * q3);
            y[l + 96] = bf16_rne(d * sc[is + 6] * q4);
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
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
    drop_hc_fp8();
    for (void* p : allocs_) cudaFree(p);
    for (const void* k : hc8_keys_) K::hc8_release(k);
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

const TensorRef& Weights::tensor_n(const std::string& name, int type, int64_t n_elements) const {
    const TensorRef& t = tensor_any(name);
    const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
    if ((type >= 0 && t.type != type) || n != n_elements)
        throw std::runtime_error("unexpected type/size: " + name + " type " + std::to_string(t.type) + ", " + std::to_string(n) + " elements (want " +
                                 std::to_string(n_elements) + ")");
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
    hc8_keys_.push_back(key);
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

HcMat Weights::make_hc8_bf16(const void* bf16_dev, int rows, int cols, int g, const char* what) {
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    const void* key = K::hc8_register(nullptr, rows, cols, &q, &s);
    if (key == nullptr || q == nullptr) throw std::runtime_error(std::string("hc8_register failed: ") + what);
    hc8_keys_.push_back(key);
    const int gpr = cols / g, srow = (gpr + 7) & ~7;
    cuda_check(cudaMemset(s, 0, (size_t) rows * srow * 2), what);
    const int64_t groups = (int64_t) rows * cols / g;
    const unsigned grid = (unsigned) ((groups + 255) / 256);
    if (g == 16) hc8_quant_bf16_kernel<16><<<grid, 256>>>((const uint16_t*) bf16_dev, groups, gpr, srow, q, s);
    else hc8_quant_bf16_kernel<32><<<grid, 256>>>((const uint16_t*) bf16_dev, groups, gpr, srow, q, s);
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

const TensorRef& Weights::dense(const std::string& name, const char* role, std::initializer_list<int64_t> ne, bool bf16_ok) {
    const TensorRef& t = tensor(name, -1, ne);
    if ((bf16_ok || dense_i8_takes_bf16(name)) && t.type == kBF16) {   // (FLE_BASALT_DENSE_I8=1: BF16 is the better source of the int8 rows, which replace it at the end of build())
        need_aligned(t.data, 16, name);
        note_type(role, t.type);
        return t;
    }
    if (t.type == K::kNativeI8Row || !K::native_mmvq_supported(t.type))
        throw std::runtime_error(std::string("no Basalt kernel for ") + role + " in " + type_name(t.type) + ": " + name);
    // the bytes native_mmvq reads for this type and shape must be the tensor's (guards against a type id that means something else here)
    size_t want = 0;
    try {
        want = K::native_mmvq_weight_bytes(t.type, (int) t.ne[0], (int) t.ne[1]);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("native_mmvq refuses ") + role + " " + type_name(t.type) + " " + name + ": " + e.what());
    }
    if (want != t.nbytes)
        throw std::runtime_error(std::string("byte count of ") + name + " (" + type_name(t.type) + "): " + std::to_string(t.nbytes) + ", native_mmvq reads " +
                                 std::to_string(want));
    need_aligned(t.data, 16, name);
    note_type(role, t.type);
    return t;
}

HcMat Weights::make_hc8_q8_0(const void* q8_dev, int rows, int cols, int g, const char* what) {
    if (cols % 32 != 0 || (g != 16 && g != 32)) throw std::runtime_error(std::string("make_hc8_q8_0: unsupported shape: ") + what);
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    const void* key = K::hc8_register(nullptr, rows, cols, &q, &s);
    if (key == nullptr || q == nullptr) throw std::runtime_error(std::string("hc8_register failed: ") + what);
    hc8_keys_.push_back(key);
    const int gpr = cols / g, srow = (gpr + 7) & ~7;
    cuda_check(cudaMemset(s, 0, (size_t) rows * srow * 2), what);
    const int64_t nblk = (int64_t) rows * (cols / 32);
    hc8_from_q8_0_kernel<<<(unsigned) ((nblk + 255) / 256), 256>>>((const uint8_t*) q8_dev, rows, cols, g, srow, q, s);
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

HcMat Weights::make_hc8_any(const TensorRef& t, size_t row_off, int rows, int cols, int g, const char* what) {
    if (t.type == kF16) return make_hc8((const uint8_t*) t.data + row_off * (size_t) cols * 2, rows, cols, g, what);
    if (t.type == kQ8_0) return make_hc8_q8_0((const uint8_t*) t.data + row_off * (size_t) (cols / 32) * 34, rows, cols, g, what);
    if (t.type == kBF16) return make_hc8_bf16((const uint8_t*) t.data + row_off * (size_t) cols * 2, rows, cols, g, what);
    if ((t.type == kQ4K || t.type == kQ5K || t.type == kQ6K) && cols % 256 == 0) {   // the 16 GB quant's draft layer: dequantized once, then as BF16
        uint16_t* tmp = nullptr;
        cuda_check(cudaMalloc(&tmp, (size_t) rows * cols * 2), what);
        basalt::kernels::dequant_bf16(t.type, t.data, (int64_t) row_off, rows, cols, tmp, nullptr);
        sync_check(what);
        const HcMat m = make_hc8_bf16(tmp, rows, cols, g, what);
        cuda_check(cudaFree(tmp), what);
        return m;
    }
    throw std::runtime_error(std::string("hyper-connection matrix is not F16, BF16 or Q8_0 (") + type_name(t.type) + "): " + what);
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

const uint16_t* Weights::q6_k_to_bf16(const TensorRef& t, int rows, int n, MemCat c, const char* what) {
    if (n % 256 != 0 || t.nbytes != (size_t) rows * (n / 256) * 210)
        throw std::runtime_error(std::string("q6_k_to_bf16: unexpected shape or size: ") + what);
    uint16_t* d = (uint16_t*) dalloc((size_t) rows * n * 2, c, what);
    const int64_t nblk = (int64_t) rows * (n / 256);
    q6_k_to_bf16_kernel<<<(unsigned) ((nblk + 255) / 256), 256>>>((const uint8_t*) t.data, rows, n, d);
    sync_check(what);
    return d;
}

void Weights::build_hc_half(int il, bool attn, HcHalf& H) {
    const std::string p = attn ? "hc_attn_" : "hc_ffn_";
    const TensorRef& tn = tensor_n(blk(il, (p + "norm.weight").c_str()), kF32, (int64_t) kEmbd * kHc);   // {2048, 4} or {8192} (V2: the draft file)
    H.norm = (const float*) tn.data;
    // F16 (the main model) or Q8_0 (V2: the MTP v2 draft file)
    const TensorRef& tdi = tensor(blk(il, (p + "down_inject.weight").c_str()), -1, {kHcDim, kLr + kHc});
    H.down = make_hc8_any(tdi, 0, kLr, kHcDim, 32, "hc down");
    H.inject = make_hc8_any(tdi, kLr, kHc, kHcDim, 32, "hc inject");
    const TensorRef& tup = tensor(blk(il, (p + "up.weight").c_str()), -1, {kLr, kHcDim});
    H.up = make_hc8_any(tup, 0, kHcDim, kLr, 16, "hc up");
}

// Marble MoE (FLE_BASALT_MOE_CACHE=1): the device mirror of FLE's MoE cache
void Weights::build_stage() {
    const TensorRef& tc = tensor_any("fle.moecache.ctl");
    auto* ctl = (fle_basalt_moecache_ctl*) const_cast<void*>(tc.data);
    if (ctl->magic != FLE_BASALT_MOECACHE_MAGIC || ctl->n_layer != (uint32_t) kLayers || ctl->n_expert != (uint32_t) kExperts || ctl->n_slot_words == 0 ||
        tc.nbytes < sizeof(fle_basalt_moecache_ctl) + 4ull * (kLayers * kExperts + ctl->n_slot_words + 2ull * ctl->log_cap))
        throw std::runtime_error("fle.moecache.ctl: bad block (magic, shape or size)");
    MoeStage& S = stage;
    S.ctl = ctl;
    S.n_slot_words = (int) ctl->n_slot_words;
    S.log_cap = ctl->log_cap;
    int n_groups = 0;
    for (int il = 0; il < kLayers; ++il) {
        const TensorRef* g = find("fle.moecache.blk." + std::to_string(il) + ".gate");
        if (g) n_groups = std::max(n_groups, (int) g->ne[2] + 1);
    }
    S.n_groups = std::max(1, n_groups);
    S.res_all = (int32_t*) dalloc((size_t) kLayers * kExperts * 4, kMemExpertTables, "moecache res");
    S.own = (int32_t*) dalloc((size_t) S.n_slot_words * 4, kMemExpertTables, "moecache own");
    S.ref = (uint8_t*) dalloc((size_t) S.n_slot_words, kMemExpertTables, "moecache ref");
    S.hand = (uint32_t*) dalloc((size_t) S.n_groups * 4, kMemExpertTables, "moecache hand");
    S.copy_list = (int32_t*) dalloc((size_t) (1 + 2 * kExperts) * 4, kMemExpertTables, "moecache copy list");
    S.dlog = (int32_t*) dalloc((size_t) std::max<uint32_t>(1, S.log_cap) * 8, kMemExpertTables, "moecache log");
    S.dlog_n = (uint32_t*) dalloc(16, kMemExpertTables, "moecache log n");
    cuda_check(cudaMemset(S.hand, 0, (size_t) S.n_groups * 4), "moecache hand");
    cuda_check(cudaMemset(S.dlog_n, 0, 16), "moecache log n");
    cuda_check(cudaMemset(S.copy_list, 0, 4), "moecache copy list");
    S.on = true;
    // Marble V5c, Basalt side (LOSSY): FLE's CPU pool computes thin misses
    if (const TensorRef* tb = find("fle.moehybrid.box")) {
        auto* box = (const fle_basalt_moehybrid_box*) tb->data;
        if (box->magic != FLE_BASALT_MOEHYBRID_MAGIC || box->n_embd != (uint32_t) kEmbd || box->max_tok < 8 || box->max_ent < 64 ||
            box->max_ent > FLE_BASALT_MOEHYBRID_MAX_ENT ||
            tb->nbytes < FLE_BASALT_MOEHYBRID_HDR + 8ull * box->max_ent + 4ull * box->n_embd * (box->max_tok + box->max_ent))
            throw std::runtime_error("fle.moehybrid.box: bad box (magic, shape or size)");
        S.box_dev = const_cast<uint8_t*>(host_dev(*tb, "fle.moehybrid.box"));
        S.res_plan = (int32_t*) dalloc((size_t) kExperts * 4, kMemExpertTables, "moehybrid res_plan");
        S.hyb_ctr = (uint32_t*) dalloc(16, kMemExpertTables, "moehybrid ctr");
        S.hyb_ent = (int32_t*) dalloc((size_t) box->max_ent * 4, kMemExpertTables, "moehybrid ent");
        cuda_check(cudaMemset(S.hyb_ctr, 0, 16), "moehybrid ctr");
        S.hyb_max_rows = (int) box->max_rows;
        S.hyb_max_ent = (int) box->max_ent;
        S.hyb_max_tok = (int) box->max_tok;
        S.hyb_timeout_ns = 1000ull * (box->timeout_us ? box->timeout_us : 200000u);
        std::fprintf(stderr, "fle-basalt moe-hybrid: library took the job box (LOSSY): misses of at most %d rows (0 = any) are computed by FLE's CPU pool instead of staged over the bus\n",
                     S.hyb_max_rows);
    }
    stage_mirror(*this, nullptr);   // FLE wrote the first mirror before init
}

const uint8_t* Weights::host_dev(const TensorRef& t, const std::string& name) const {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, t.data) != cudaSuccess || a.type != cudaMemoryTypeHost || a.devicePointer == nullptr) {
        cudaGetLastError();
        throw std::runtime_error("host expert tensor is not page-locked and mapped (FLE_MOE_PINNED=1 missing?): " + name);
    }
    return (const uint8_t*) a.devicePointer;
}

// Marble MoE: the experts of a cached layer from FLE's banks (hits) and its page-locked host tensors (misses, staged by the device)
bool Weights::build_experts_cached(int il, Experts& E) {
    const std::string pre = "fle.moecache.blk." + std::to_string(il) + ".";
    const TensorRef* bg_ = find(pre + "gate");
    const TensorRef* bu_ = find(pre + "up");
    const TensorRef* bd_ = find(pre + "down");
    if (!stage.on || !bg_ || !bu_ || !bd_) return false;
    const TensorRef& tg = tensor_any(blk(il, "ffn_gate_exps.weight"));
    const TensorRef& tu = tensor_any(blk(il, "ffn_up_exps.weight"));
    const TensorRef& td = tensor_any(blk(il, "ffn_down_exps.weight"));
    auto shape_ok = [](const TensorRef& t, int64_t a, int64_t b) { return t.ne[0] == a && t.ne[1] == b && t.ne[2] == kExperts && t.ne[3] == 1; };
    if (!shape_ok(tg, kEmbd, kFf) || !shape_ok(tu, kEmbd, kFf) || !shape_ok(td, kFf, kEmbd))
        throw std::runtime_error("moecache: unexpected expert shape in layer " + std::to_string(il));
    if (bg_->type != tg.type || bu_->type != tu.type || bd_->type != td.type || bg_->ne[0] != bu_->ne[0] || bg_->ne[0] != bd_->ne[0] ||
        bg_->ne[1] != bu_->ne[1] || bg_->ne[1] != bd_->ne[1])
        throw std::runtime_error("moecache: bank entries disagree in layer " + std::to_string(il));
    for (const TensorRef* b : {bg_, bu_, bd_}) {
        cudaPointerAttributes a{};
        if (cudaPointerGetAttributes(&a, b->data) != cudaSuccess || a.type != cudaMemoryTypeDevice || a.device != gpu) {
            cudaGetLastError();
            throw std::runtime_error("moecache: bank not in device memory of GPU " + std::to_string(gpu) + " (layer " + std::to_string(il) + ")");
        }
    }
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
    if (bg % 16 || bd % 16) throw std::runtime_error("expert stride not a multiple of 16");
    need_aligned(bg_->data, 16, "moecache gate bank");
    need_aligned(bu_->data, 16, "moecache up bank");
    need_aligned(bd_->data, 16, "moecache down bank");
    need_aligned(tg.data, 16, "ffn_gate_exps (host)");
    need_aligned(tu.data, 16, "ffn_up_exps (host)");
    need_aligned(td.data, 16, "ffn_down_exps (host)");
    // the banks: slot s at bank + s * stride (the stride of the host tensor, FLE checks nb[2]); the kernels take slot s as "expert" s
    E.gate = (const uint8_t*) bg_->data;
    E.up = (const uint8_t*) bu_->data;
    E.down = (const uint8_t*) bd_->data;
    E.g_stride = bg;
    E.u_stride = bu;
    E.d_stride = bd;
    L.up_off = (size_t) ((uintptr_t) E.up - (uintptr_t) E.gate);
    L.down_off = (size_t) ((uintptr_t) E.down - (uintptr_t) E.gate);
    L.g_base = (uint64_t) (uintptr_t) E.gate;
    L.g_stride = bg;
    L.d_delta = (size_t) (bd - bg);
    E.L = L;
    E.stage = true;
    E.hg = host_dev(tg, blk(il, "ffn_gate_exps.weight"));
    E.hu = host_dev(tu, blk(il, "ffn_up_exps.weight"));
    E.hd = host_dev(td, blk(il, "ffn_down_exps.weight"));
    E.own_off = (int) bg_->ne[0];   // ne = { own_off, n_slots, group, 1 } is the bank entry's meta (see fle_basalt.h)
    E.n_slots = (int) bg_->ne[1];
    E.grp = (int) bg_->ne[2];
    E.res = stage.res_all + (size_t) il * kExperts;
    E.slot_off = nullptr;
    // a window (up to 8 rows with pending rows) selects at most 8 x 8 = 64 distinct experts per layer.  The staging protects only the slots
    // of the experts this layer selects now (moe_stage_kernel: old / 256 == il && s_sel[old % 256]), so a miss finds a victim whenever the
    // group has at least as many slots as the layer selects: at most 63 others are protected.  The kernel's linear pass after the CLOCK makes
    // that a guarantee.  Until 15.12.2026 this asked for 128 slots ("twice that"), which a small cache with many groups (mixed quants such as
    // Tess-S-D1 at --moe-cache-mib 3000: groups of one layer with 65 slots) did not meet: init failed with "bad slot range in layer 1".
    constexpr int kStageMinSlots = 8 * 8;
    if (E.n_slots < kStageMinSlots)
        throw std::runtime_error("moecache: the group of layer " + std::to_string(il) + " has " + std::to_string(E.n_slots) + " slots, the staging needs " +
                                 std::to_string(kStageMinSlots) + " (8 rows x top-8); give --moe-cache-mib more");
    if (E.own_off < 0 || E.own_off + E.n_slots > stage.n_slot_words || E.grp < 0 || E.grp >= stage.n_groups)
        throw std::runtime_error("moecache: bad slot range in layer " + std::to_string(il) + " (own_off " + std::to_string(E.own_off) + ", " +
                                 std::to_string(E.n_slots) + " slots, group " + std::to_string(E.grp) + ", " + std::to_string(stage.n_slot_words) +
                                 " slot words, " + std::to_string(stage.n_groups) + " groups)");
    return true;
}

void Weights::build_experts(int il, Experts& E) {
    if (build_experts_nvfp4(il, E)) return;   // fp4 variant: experts in NVFP4 (fle_nvfp4.cu)
    if (build_experts_cached(il, E)) return;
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
    // P3: any native_mmvq type (shared_expert_multi runs gate/up/down through native_mmvq with the types given)
    const TensorRef& tg = dense(blk(il, "ffn_gate_shexp.weight"), "shexp gate/up", {kEmbd, kFf});
    const TensorRef& tu = dense(blk(il, "ffn_up_shexp.weight"), "shexp gate/up", {kEmbd, kFf});
    const TensorRef& td = dense(blk(il, "ffn_down_shexp.weight"), "shexp down", {kFf, kEmbd});
    L.shexp.gate_type = tg.type;
    L.shexp.up_type = tu.type;
    L.shexp.down_type = td.type;
    L.shexp.gate_data = tg.data;
    L.shexp.up_data = tu.data;
    L.shexp.down_data = td.data;
    const size_t q81 = std::max(K::native_q8_1_bytes(kEmbd, 8), K::native_q8_1_bytes(kFf, 8));
    L.shexp.q8_1 = dalloc(q81, kMemScratch, "shexp q8_1 scratch");
    build_experts(il, L.experts);
}

void Weights::build_layer(int il) { build_layer_into(il, layers[il]); }

void Weights::build_layer_into(int il, Layer& L) {
    L.il = il;
    L.qsa = t_.count(blk(il, "attn_q.weight")) != 0;
    build_hc_half(il, true, L.attn);
    build_hc_half(il, false, L.ffn);
    if (!L.qsa) {
        const TensorRef& tq = dense(blk(il, "attn_qkv_gate.weight"), "gdn attn_qkv_gate", {kEmbd, 12288});
        const TensorRef& to = dense(blk(il, "ssm_out.weight"), "gdn ssm_out", {4096, kEmbd});
        // P3: the mid chain (one kernel for qkv + z, recurrence, out) takes Q8_0, Q4_K, Q5_K, Q6_K, IQ3_S, IQ4_XS, and all three Q8_0 or none of them
        // (mid_chain.cu types_ok); qkv and z share one tensor, so q is Q8_0 exactly when o must be
        auto mid_type = [](int t) { return t == kQ8_0 || t == kQ4K || t == kQ5K || t == kQ6K || t == kIQ3S || t == kIQ4XS || t == kBF16; };   // (BF16: only as the source of int8 rows)
        if (!mid_type(tq.type) || !mid_type(to.type) || ((tq.type == kQ8_0) != (to.type == kQ8_0)))
            throw std::runtime_error(std::string("no Basalt mid chain for GDN layer ") + std::to_string(il) + ": attn_qkv_gate " + type_name(tq.type) + ", ssm_out " +
                                     type_name(to.type) + " (Q8_0/Q4_K/Q5_K/Q6_K/IQ3_S/IQ4_XS, all Q8_0 or none)");
        L.wq = tq.data;
        L.wz = (const uint8_t*) tq.data + (size_t) 8192 * (tq.nbytes / 12288);   // rows 8192.. = z (create_merged: qkv before z); Q8_0: 8192 * 2176
        need_aligned(L.wz, 16, "attn_qkv_gate z rows");
        L.t_q = L.t_z = tq.type;
        L.wo = to.data;
        L.t_o = to.type;
        // beta/alpha as BF16 [64][2048]: a copy from Q8_0, P3: FLE's BF16 tensor in place (same row order)
        const TensorRef& tba = tensor(blk(il, "ssm_beta_alpha.weight"), -1, {kEmbd, 64});
        const uint16_t* d = nullptr;
        if (tba.type == kQ8_0) d = q8_0_to_bf16(tba, 64, kEmbd, kMemBetaAlpha, "beta_alpha");
        else if (tba.type == kQ6K) d = q6_k_to_bf16(tba, 64, kEmbd, kMemBetaAlpha, "beta_alpha");   // 18.12.: 24-GB-Quants (iq4xs-r6-hc16)
        else if (tba.type == kBF16) {
            need_aligned(tba.data, 16, "ssm_beta_alpha");
            d = (const uint16_t*) tba.data;
        } else throw std::runtime_error(std::string("ssm_beta_alpha is not Q8_0, Q6_K or BF16 (") + type_name(tba.type) + "): " + blk(il, "ssm_beta_alpha.weight"));
        note_type("gdn ssm_beta_alpha", tba.type);
        L.w_beta = d;
        L.w_alpha = d + (size_t) 32 * kEmbd;
        L.conv_w = (const float*) tensor(blk(il, "ssm_conv1d.weight"), kF32, {4, 8192}).data;
        L.dt = (const float*) tensor(blk(il, "ssm_dt.bias"), kF32, {32}).data;
        L.ssm_a = (const float*) tensor(blk(il, "ssm_a"), kF32, {32}).data;
        L.gamma = (const float*) tensor(blk(il, "ssm_norm.weight"), kF32, {128}).data;
    } else {
        // P3: q / o through dense_proj (dense_tc where it takes type and shape, else native_mmvq); k / v also BF16 (bf16_gemv on the float rows, as the indexer)
        const TensorRef& tq = dense(blk(il, "attn_q.weight"), "qsa attn_q", {kEmbd, 8192});
        const TensorRef& tk = dense(blk(il, "attn_k.weight"), "qsa attn_k/v", {kEmbd, 512}, true);
        const TensorRef& tv = dense(blk(il, "attn_v.weight"), "qsa attn_k/v", {kEmbd, 512}, true);
        const TensorRef& to = dense(blk(il, "attn_output.weight"), "qsa attn_output", {4096, kEmbd});
        L.wq = tq.data;
        L.wk = tk.data;
        L.wv = tv.data;
        L.wo = to.data;
        L.t_q = tq.type;
        L.t_k = tk.type;
        L.t_v = tv.type;
        L.t_o = to.type;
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
    // F16 as before; P3: BF16 (the F16 quantizer with a BF16 read) and Q8_0 (lossless, as the layers' hc matrices)
    const TensorRef& thd = tensor("output_hc_down.weight", -1, {kHcDim, kLr});
    head.hc.down = make_hc8_any(thd, 0, kLr, kHcDim, 32, "output_hc down");
    const TensorRef& thu = tensor("output_hc_up.weight", -1, {kLr, kHcDim});
    head.hc.up = make_hc8_any(thu, 0, kHcDim, kLr, 16, "output_hc up");
    note_type("output_hc", thd.type);
    note_type("output_hc", thu.type);
    const TensorRef& to = dense("output.weight", "output", {kEmbd, 248320});   // P3: any native_mmvq type (Q6_K: native_mmvq's own kernel)
    head.w = to.data;
    head.t_out = to.type;
    // FLE keeps token_embd on the host (CPU lookup): then Basalt gets FLE's embedding rows as input in S2 (FLE's to_float, any type); here only the pointer
    // is kept (P3: and the type, for fle_check's embedding row)
    const TensorRef& te = tensor_any("token_embd.weight");
    if (te.ne[0] != kEmbd || te.ne[1] != 248320 || te.ne[2] != 1 || te.ne[3] != 1) throw std::runtime_error("unexpected token_embd shape");
    head.embd_type = te.type;
    head.embd_row_bytes = (size_t) (te.nbytes / (uint64_t) te.ne[1]);
    note_type("token_embd", te.type);
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, te.data) == cudaSuccess && a.type == cudaMemoryTypeDevice && a.device == gpu) head.embd = te.data;
    else {
        cudaGetLastError();
        head.embd_host = te.data;
    }
}

void Weights::build_ple(int il) {
    // key / value as BF16: a copy from Q8_0, P3: FLE's BF16 tensors in place (same row order)
    auto bf16_rows = [&](const char* name, int rows, const char* what) -> const uint16_t* {
        const TensorRef& t = tensor(blk(il, name), -1, {kEmbd, rows});
        note_type("ple key/value", t.type);
        if (t.type == kQ8_0) return q8_0_to_bf16(t, rows, kEmbd, kMemPle, what);
        if (t.type == kBF16) {
            need_aligned(t.data, 16, name);
            return (const uint16_t*) t.data;
        }
        throw std::runtime_error(std::string(name) + " is not Q8_0 or BF16 (" + type_name(t.type) + ")");
    };
    ple1.key_bf16 = bf16_rows("ple_key.weight", 8192, "ple_key");
    ple1.value_bf16 = bf16_rows("ple_value.weight", kEmbd, "ple_value");
    // conv1d: the kernel reads F16; P3: BF16 -> an F16 copy (64 KiB), the values F16 does not hold exactly are counted (report)
    const TensorRef& tc = tensor(blk(il, "ple_conv1d.weight"), -1, {4, 1, 8192});
    note_type("ple conv1d", tc.type);
    if (tc.type == kF16) ple1.conv1d_f16 = (const uint16_t*) tc.data;
    else if (tc.type == kBF16) {
        const int64_t n = (int64_t) 4 * 8192;
        uint16_t* d = (uint16_t*) dalloc((size_t) n * 2, kMemPle, "ple_conv1d f16");
        unsigned long long* cnt = (unsigned long long*) dalloc(8, kMemScratch, "ple_conv1d f16");
        cuda_check(cudaMemset(cnt, 0, 8), "ple_conv1d f16");
        bf16_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256>>>((const uint16_t*) tc.data, d, n, cnt);
        sync_check("ple_conv1d f16");
        unsigned long long h = 0;
        cuda_check(cudaMemcpy(&h, cnt, 8, cudaMemcpyDeviceToHost), "ple_conv1d f16");
        ple_conv_inexact = h;
        ple1.conv1d_f16 = d;
    } else throw std::runtime_error(std::string("ple_conv1d is not F16 or BF16 (") + type_name(tc.type) + ")");
    ple1.norm_key = (const float*) tensor(blk(il, "ple_norm_key.weight"), kF32, {kEmbd, kHc}).data;
    ple1.norm_query = (const float*) tensor(blk(il, "ple_norm_query.weight"), kF32, {kEmbd, kHc}).data;
    ple1.norm_conv = (const float*) tensor(blk(il, "ple_norm_conv.weight"), kF32, {kEmbd, kHc}).data;
}

void Weights::build_mtp() {
    cuda_check(cudaSetDevice(gpu), "cudaSetDevice");
    const size_t hc8_before = K::hc8_bytes();
    build_layer_into(40, mtp);   // blk.40 of the draft file: HC (Q8_0), QSA attention with indexer, MoE (256 x Q8_0 stacked) + shared expert
    if (!mtp.qsa) throw std::runtime_error("draft layer 40 is not a QSA layer");
    // eh_proj Q8_0 {4096 in, 2048 out}: each output row holds e (input 0..2047, blocks 0..63) then h (2048..4095, blocks 64..127) -> two [2048][2048] Q8_0 copies
    const TensorRef& teh = tensor("blk.40.nextn.eh_proj.weight", -1, {2 * kEmbd, kEmbd});
    if (teh.type != kQ8_0 && teh.type != kQ4K && teh.type != kQ5K && teh.type != kQ6K) throw std::runtime_error(std::string("eh_proj is ") + type_name(teh.type));
    nextn.eh_type = teh.type;
    const size_t row = teh.nbytes / kEmbd, half_row = row / 2;   // 2048 values are whole blocks in every one of these formats
    void* eh_e = dalloc(half_row * kEmbd, kMemMtp, "eh_proj e half");
    void* eh_h = dalloc(half_row * kEmbd, kMemMtp, "eh_proj h half");
    cuda_check(cudaMemcpy2D(eh_e, half_row, teh.data, row, half_row, kEmbd, cudaMemcpyDeviceToDevice), "eh_proj e half");
    cuda_check(cudaMemcpy2D(eh_h, half_row, (const uint8_t*) teh.data + half_row, row, half_row, kEmbd, cudaMemcpyDeviceToDevice), "eh_proj h half");
    nextn.eh_e = eh_e;
    nextn.eh_h = eh_h;
    nextn.enorm = (const float*) tensor_n("blk.40.nextn.enorm.weight", kF32, kEmbd).data;
    nextn.hnorm = (const float*) tensor_n("blk.40.nextn.hnorm.weight", kF32, (int64_t) kEmbd * kHc).data;
    nextn.head.norm = (const float*) tensor_n("blk.40.nextn.hc_head_norm.weight", kF32, (int64_t) kEmbd * kHc).data;
    const TensorRef& thd = tensor("blk.40.nextn.hc_head_down.weight", -1, {kHcDim, kLr});
    nextn.head.down = make_hc8_any(thd, 0, kLr, kHcDim, 32, "hc_head down");
    const TensorRef& thu = tensor("blk.40.nextn.hc_head_up.weight", -1, {kLr, kHcDim});
    nextn.head.up = make_hc8_any(thu, 0, kHcDim, kLr, 16, "hc_head up");
    const TensorRef& to = tensor_any("output.weight");   // device or host memory (out_host)
    if (to.ne[0] != kEmbd || to.ne[1] != 248320 || to.ne[2] != 1 || to.ne[3] != 1) throw std::runtime_error("unexpected output.weight shape (draft)");
    if (to.type != kQ8_0 && to.type != kQ4K && to.type != kQ5K && to.type != kQ6K) throw std::runtime_error(std::string("output.weight (draft) is ") + type_name(to.type));
    need_aligned(to.data, 16, "output.weight (draft)");
    nextn.out_type = to.type;
    nextn.out_w = to.data;
    cudaPointerAttributes ao{};
    nextn.out_host = !(cudaPointerGetAttributes(&ao, to.data) == cudaSuccess && ao.type == cudaMemoryTypeDevice);
    cudaGetLastError();
    const TensorRef& te = tensor_any("token_embd.weight");
    nextn.embd_type = te.type;
    if ((te.type != kQ8_0 && te.type != kBF16) || te.ne[0] != kEmbd || te.ne[1] != 248320) throw std::runtime_error("unexpected token_embd shape/type (draft)");
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, te.data) == cudaSuccess && a.type == cudaMemoryTypeDevice && a.device == gpu) nextn.embd = te.data;
    else {
        cudaGetLastError();
        nextn.embd_host = te.data;
    }
    hc8_bytes_total = K::hc8_bytes() - hc8_before;
    mem[kMemHc8] = hc8_bytes_total;
}

void Weights::build(int il0, int il1, bool with_head, bool with_ple) {
    cuda_check(cudaSetDevice(gpu), "cudaSetDevice");
    const size_t hc8_before = K::hc8_bytes();
    if (!stage.on && t_.count("fle.moecache.ctl")) build_stage();
    for (int il = il0; il < il1; ++il) build_layer(il);
    if (with_head) build_head();
    if (with_head) make_hc_fp8();   // FLE_BASALT_HC_FP8
    if (with_ple && t_.count(blk(1, "ple_key.weight"))) build_ple(1);
    make_dense_fp4();   // FLE_BASALT_DENSE_FP4 (reads FLE's own tensors: before the int8 rows take their places)
    make_dense_i8();   // FLE_BASALT_DENSE_I8
    hc8_bytes_total = K::hc8_bytes() - hc8_before;
    mem[kMemHc8] = hc8_bytes_total;
}

// P3: the types FLE loaded, per dense role (Q8_0 / F16 / BF16 as before on the production quant); one line, also printed by fle_basalt_init
std::string Weights::types_line() const {
    std::ostringstream o;
    o << "dense types (P3):";
    for (const auto& r : role_types) {
        o << " " << r.first << " [";
        bool first = true;
        for (const auto& t : r.second) {
            o << (first ? "" : " ") << type_name(t.first) << " x" << t.second;
            first = false;
        }
        o << "]";
    }
    if (ple_conv_inexact) o << "; ple_conv1d BF16 values not F16-exact: " << ple_conv_inexact << " of 32768";
    return o.str();
}

std::string Weights::report() const {
    std::ostringstream o;
    uint64_t total = 0;
    char b[200];
    const double mib = 1048576.0;
    // planned values: M2D-ENTWURF.md 3.2 (hc8 359, router 40, shexp gate 0.2, beta/alpha 7.5, PLE 40)
    static const double plan[kMemCats] = {359.0, 40.0, 0.2, 7.5, 40.0, -1.0, -1.0, -1.0};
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
    std::snprintf(b, sizeof(b), "  layers built: %d, in place (no copy): dense projections (FLE's types), F32/BF16 tensors, token_embd, output, routed experts (stacked)\n", ne);
    o << b;
    uint64_t inx_r = 0, inx_s = 0;
    for (const Layer& L : layers) if (L.il >= 0) { inx_r += L.router_inexact; inx_s += L.shexp_gate_inexact; }
    std::snprintf(b, sizeof(b), "  router F32 values not BF16-exact: %llu, shexp gate: %llu (0 = lossless)\n", (unsigned long long) inx_r, (unsigned long long) inx_s);
    o << b;
    o << "  " << types_line() << "\n";
    if (mtp.il >= 0) {   // V2
        std::snprintf(b, sizeof(b), "  MTP draft layer %d built (experts types %d/%d/%d, router not BF16-exact: %llu); token_embd %s\n", mtp.il, mtp.experts.gu_type,
                      mtp.experts.up_type, mtp.experts.d_type, (unsigned long long) mtp.router_inexact, nextn.embd ? "on the device" : "on the host");
        o << b;
    }
    return o.str();
}

}  // namespace fle_basalt
