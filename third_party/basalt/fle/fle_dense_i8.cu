// fle_dense_i8.cu - FLE code (MIT like the rest of FLE): int8 rows with one FP32 scale a row from FLE's dense tensors (see fle_dense_i8.h).
#include "fle_dense_i8.h"

#include "fle_weights.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/i8_rows.cuh"

namespace fle_basalt {
namespace {

// value c of a source row: Q8_0 blocks of 34 bytes (fp16 scale, 32 codes), BF16 or F16
template <int TYPE>
__device__ __forceinline__ float src_value(const uint8_t* row, int c) {
    if constexpr (TYPE == kQ8_0) {
        const uint8_t* b = row + (size_t) (c >> 5) * 34;
        return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(b))) * (float) reinterpret_cast<const int8_t*>(b + 2)[c & 31];
    } else if constexpr (TYPE == kBF16) {
        return __uint_as_float((uint32_t) reinterpret_cast<const uint16_t*>(row)[c] << 16);
    } else {
        return __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(row)[c]));
    }
}

// one block of 256 a row, i8::quantize's arithmetic (i8_rows.cuh)
template <int TYPE>
__global__ void __launch_bounds__(256) dense_i8_rows_kernel(const uint8_t* __restrict__ src, size_t row_bytes, int cols, int8_t* __restrict__ codes, float* __restrict__ scales) {
    namespace R = basalt::prefill::i8;
    __shared__ float red[256 / 32];
    const uint8_t* row = src + (size_t) blockIdx.x * row_bytes;
    float a = 0.0f;
    for (int c = threadIdx.x; c < cols; c += 256) a = fmaxf(a, fabsf(src_value<TYPE>(row, c)));
    const float amax = R::block_amax<256>(a, red), inv = R::row_inv(amax);
    int8_t* out = codes + (size_t) blockIdx.x * cols;
    for (int c = threadIdx.x; c < cols; c += 256) out[c] = R::code(src_value<TYPE>(row, c), inv);
    if (threadIdx.x == 0) scales[blockIdx.x] = R::row_scale(amax);
}

constexpr size_t kReserve = (size_t) 1024 << 20;

int env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    return v != nullptr && *v != 0 ? std::atoi(v) : def;
}

}  // namespace

int dense_i8_mode() {
    static const int m = [] {
        const int v = env_int("FLE_BASALT_DENSE_I8", 0);
        return v == 1 || v == 2 ? v : 0;
    }();
    return m;
}
int dense_i8_parts() {
    static const int m = env_int("FLE_BASALT_DENSE_I8_TEILE", 7) & 7;
    return m;
}
size_t dense_i8_bytes(int64_t n_out, int64_t n_in) { return ((size_t) n_out * (size_t) n_in + (size_t) n_out * 4 + 255) & ~(size_t) 255; }
bool dense_i8_takes_bf16(const std::string& name) {
    return dense_i8_mode() == 1 && dense_i8_parts() == 7 && name.compare(0, 4, "blk.") == 0 && name.compare(0, 7, "blk.40.") != 0;
}
bool dense_i8_source(int t) { return t == kQ8_0 || t == kBF16 || t == kF16; }

void dense_i8_rows(int type, const void* src, int64_t n_out, int64_t n_in, void* dst, void* stream) {
    if (!dense_i8_source(type) || n_out <= 0 || n_in % 256 != 0 || ((uintptr_t) dst & 15) != 0)
        throw std::runtime_error("dense int8 rows: [" + std::to_string(n_out) + "][" + std::to_string(n_in) + "] from " + type_name(type));
    const cudaStream_t s = (cudaStream_t) stream;
    int8_t* codes = (int8_t*) dst;
    float* scales = (float*) (codes + (size_t) n_out * (size_t) n_in);
    const uint8_t* w = (const uint8_t*) src;
    const unsigned grid = (unsigned) n_out;
    if (type == kQ8_0) dense_i8_rows_kernel<kQ8_0><<<grid, 256, 0, s>>>(w, (size_t) (n_in / 32) * 34, (int) n_in, codes, scales);
    else if (type == kBF16) dense_i8_rows_kernel<kBF16><<<grid, 256, 0, s>>>(w, (size_t) n_in * 2, (int) n_in, codes, scales);
    else dense_i8_rows_kernel<kF16><<<grid, 256, 0, s>>>(w, (size_t) n_in * 2, (int) n_in, codes, scales);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("dense int8 rows: ") + cudaGetErrorString(e));
}

// Every dense projection of the layers as int8 rows in one allocation.  Mode 1 puts them in the place of FLE's tensors (Layer::w* with type kNativeI8Row: the mid chain, dense_tc
// (dense_sk.cu), the shared expert's int8-row kernels, and the prompt chain's i8_gemm.cu read them), mode 2 only makes them known to the prompt chain (i8_plane).  FLE's tensors stay
// as they are for its own graph.  Called at the end of build(); the MTP draft layer keeps its tensors.
void Weights::make_dense_i8() {
    const int mode = dense_i8_mode(), parts = dense_i8_parts();
    if (mode == 0 || parts == 0) return;
    constexpr int I8 = basalt::kernels::kNativeI8Row;
    struct Item {
        const void** w;
        int* type;
        int64_t n_out, n_in;
    };
    std::vector<Item> items;
    for (Layer& L : layers) {
        if (L.il < 0) continue;   // not built (a partial build of the check programs)
        if (!L.qsa && (parts & 1)) {
            items.push_back({&L.wq, &L.t_q, 8192, kEmbd});
            items.push_back({&L.wz, &L.t_z, 4096, kEmbd});
            items.push_back({&L.wo, &L.t_o, kEmbd, 4096});
        }
        if (L.qsa && (parts & 2)) {
            items.push_back({&L.wq, &L.t_q, 8192, kEmbd});
            items.push_back({&L.wk, &L.t_k, 512, kEmbd});
            items.push_back({&L.wv, &L.t_v, 512, kEmbd});
            items.push_back({&L.wo, &L.t_o, kEmbd, 4096});
        }
        if (parts & 4) {
            items.push_back({&L.shexp.gate_data, &L.shexp.gate_type, kFf, kEmbd});
            items.push_back({&L.shexp.up_data, &L.shexp.up_type, kFf, kEmbd});
            items.push_back({&L.shexp.down_data, &L.shexp.down_type, kEmbd, kFf});
        }
    }
    size_t bytes = 0;
    for (const Item& it : items) {
        if (!dense_i8_source(*it.type))
            throw std::runtime_error(std::string("FLE_BASALT_DENSE_I8: a dense tensor is ") + type_name(*it.type) + "; the int8 rows are made from Q8_0, BF16 or F16 only");
        bytes += dense_i8_bytes(it.n_out, it.n_in);
    }
    if (bytes == 0) return;
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    if (f < bytes + kReserve) {   // the prompt chain and the decode arena still need room
        const std::string msg = "FLE_BASALT_DENSE_I8: no room for the int8 rows (" + std::to_string(bytes >> 20) + " MiB and " + std::to_string(kReserve >> 20) + " MiB to stay free, " +
                                std::to_string(f >> 20) + " MiB free)";
        for (const Item& it : items)
            if (*it.type != kQ8_0) throw std::runtime_error(msg);   // the decode kernels take nothing but Q8_0 or int8 rows of these
        std::fprintf(stderr, "fle-basalt: %s: the dense projections stay Q8_0\n", msg.c_str());
        return;
    }
    uint8_t* at = (uint8_t*) dalloc(bytes, kMemScratch, "dense int8 rows");
    int n_q8 = 0;
    for (const Item& it : items) {
        n_q8 += *it.type == kQ8_0 ? 1 : 0;
        dense_i8_rows(*it.type, *it.w, it.n_out, it.n_in, at, nullptr);
        i8_planes[*it.w] = at;
        if (mode == 1) {
            *it.w = at;
            *it.type = I8;
        }
        at += dense_i8_bytes(it.n_out, it.n_in);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("FLE_BASALT_DENSE_I8: the conversion failed on the card");
    dense_i8_total = bytes;
    std::fprintf(stderr, "fle-basalt: dense projections as int8 rows (FLE_BASALT_DENSE_I8=%d, parts %d, LOSSY): %zu matrices (%d from Q8_0, %zu from 16-bit floats), %.1f MiB, for %s\n", mode,
                 parts, items.size(), n_q8, items.size() - (size_t) n_q8, bytes / 1048576.0, mode == 1 ? "the prompt chain and the decode windows" : "the prompt chain only");
}

}  // namespace fle_basalt
