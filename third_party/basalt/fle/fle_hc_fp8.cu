// fle_hc_fp8.cu - FLE code (MIT like the rest of FLE): E4M3 rows of the hyper-connection matrices for the decode windows and the prompt chain (see fle_hc_fp8.h).
#include "fle_hc_fp8.h"

#include "fle_weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

namespace fle_basalt {
namespace {

// Basalt's rounding of the hc_fp8 section (NInfer's row-scaled rounding, tools/convert/checkpoint_tensors.py fp8_row_quantize), as fp8_rows_kernel of fle_prompt.cu: per row the BF16
// scale RNE(amax / 448) (the smallest subnormal when that underflows), each value times the scale's FP32 reciprocal, rounded to the nearest E4M3 code (saturated, ties to even); an
// all-zero row is zero codes and a zero scale.  Source F16 (bf = 0) or BF16 (bf = 1) rows of `cols` values.  One block of 256 a row.
__global__ void __launch_bounds__(256) hc_fp8_rows_kernel(const uint16_t* __restrict__ src, int cols, int bf, uint8_t* __restrict__ codes, uint16_t* __restrict__ scales) {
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
__global__ void half_to_bf16_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(__ushort_as_half(src[i]))));
}

size_t a256(size_t n) { return (n + 255) & ~(size_t) 255; }

}  // namespace

bool hc_fp8_on() {
    static const bool on = std::getenv("FLE_BASALT_HC_FP8") != nullptr && std::strcmp(std::getenv("FLE_BASALT_HC_FP8"), "1") == 0;
    return on;
}

// The copies of every half of the 40 layers and of the head's read, registered under the keys the reads pass (HcMat::key).  All or none: a matrix that is not F16 / BF16 leaves the
// int8 copies in place for every read.  Called at the end of build().
void Weights::make_hc_fp8() {
    if (!hc_fp8_on()) return;
    struct Half {
        const HcHalf* h;
        const TensorRef *d, *u;
        int slot;   // of hc_f8, -1: the head
        bool inject;
    };
    std::vector<Half> v;
    auto good = [](const TensorRef* t, int64_t cols, int64_t rows) {
        return t != nullptr && (t->type == kF16 || t->type == kBF16) && t->ne[0] == cols && t->ne[1] == rows;
    };
    for (int il = 0; il < (int) layers.size(); ++il) {
        if (layers[(size_t) il].il < 0) return;   // a partial build (check programs) keeps the int8 copies
        for (int half = 0; half < 2; ++half) {
            const std::string p = "blk." + std::to_string(il) + (half == 0 ? ".hc_attn_" : ".hc_ffn_");
            v.push_back({half == 0 ? &layers[(size_t) il].attn : &layers[(size_t) il].ffn, find(p + "down_inject.weight"), find(p + "up.weight"), il * 2 + half, true});
        }
    }
    if (head.w == nullptr) return;
    v.push_back({&head.hc, find("output_hc_down.weight"), find("output_hc_up.weight"), -1, false});
    for (const Half& x : v) {
        if (good(x.d, kHcDim, x.inject ? kLr + kHc : kLr) && good(x.u, kLr, kHcDim)) continue;
        std::fprintf(stderr, "fle-basalt: FLE_BASALT_HC_FP8=1: a hyper-connection matrix is not F16 / BF16: the reads keep their int8 copies\n");
        return;
    }
    const size_t half_bytes = a256((size_t) kLr * kHcDim) + a256((size_t) kLr * 2) + a256((size_t) kHcDim * kLr) + a256((size_t) kHcDim * 2) + a256((size_t) kHc * kHcDim * 2);
    size_t f0 = 0, t0 = 0;
    cudaMemGetInfo(&f0, &t0);
    if (f0 < half_bytes * v.size() + ((size_t) 1024 << 20)) {   // the prompt chain and the decode arena still need room
        std::fprintf(stderr, "fle-basalt: FLE_BASALT_HC_FP8=1: no room for the E4M3 rows (%.0f MiB and 1024 MiB to stay free, %.0f MiB free): the reads keep their int8 copies\n",
                     half_bytes * v.size() / 1048576.0, f0 / 1048576.0);
        return;
    }
    uint8_t* at = (uint8_t*) dalloc(half_bytes * v.size(), kMemScratch, "hc FP8 rows");
    std::vector<HcF8> made(layers.size() * 2);
    for (const Half& x : v) {
        HcF8 f;
        f.dq = at; at += a256((size_t) kLr * kHcDim);
        f.ds = (uint16_t*) at; at += a256((size_t) kLr * 2);
        f.uq = at; at += a256((size_t) kHcDim * kLr);
        f.us = (uint16_t*) at; at += a256((size_t) kHcDim * 2);
        uint16_t* inj = (uint16_t*) at; at += a256((size_t) kHc * kHcDim * 2);
        hc_fp8_rows_kernel<<<kLr, 256>>>((const uint16_t*) x.d->data, kHcDim, x.d->type == kBF16 ? 1 : 0, f.dq, f.ds);   // rows 0..255: down (256..259: inject)
        hc_fp8_rows_kernel<<<kHcDim, 256>>>((const uint16_t*) x.u->data, kLr, x.u->type == kBF16 ? 1 : 0, f.uq, f.us);
        if (x.inject) {
            const uint16_t* src = (const uint16_t*) x.d->data + (size_t) kLr * kHcDim;
            if (x.d->type == kBF16) cudaMemcpy(inj, src, (size_t) kHc * kHcDim * 2, cudaMemcpyDeviceToDevice);
            else half_to_bf16_kernel<<<16, 256>>>(src, inj, kHc * kHcDim);
        }
        if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("FLE_BASALT_HC_FP8: the conversion could not be launched");
        basalt::kernels::hc_fp8_mix_register(x.h->down.key, f.dq, f.ds);
        basalt::kernels::hc_fp8_mix_register(x.h->up.key, f.uq, f.us);
        fp8_keys_.push_back(x.h->down.key);
        fp8_keys_.push_back(x.h->up.key);
        if (x.inject) {
            basalt::kernels::hc_fp8_mix_inject(x.h->inject.key, inj);
            fp8_keys_.push_back(x.h->inject.key);
        }
        if (x.slot >= 0) made[(size_t) x.slot] = f;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("FLE_BASALT_HC_FP8: the conversion failed on the card");
    hc_f8 = std::move(made);
    std::fprintf(stderr, "fle-basalt: hyper-connections as E4M3 rows (FLE_BASALT_HC_FP8=1, LOSSY): %zu reads, %.1f MiB, for the decode windows and the prompt chain\n", v.size(),
                 half_bytes * v.size() / 1048576.0);
}

void Weights::drop_hc_fp8() {
    for (const void* k : fp8_keys_) basalt::kernels::hc_fp8_mix_forget(k);
    fp8_keys_.clear();
    hc_f8.clear();
}

}  // namespace fle_basalt
