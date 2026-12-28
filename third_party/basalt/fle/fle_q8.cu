// FLE (Basalt-Port S5, 2026-12-11 "KV q8_0 teilen"): FLE's indexer cache rows in q8_0 (`-ctk q8_0`: the indexer cache follows type_k).
// Basalt writes the raw indexer key of a decoded token (and the pooled key when a block of 4 cells closes) into FLE's row, and the hand-over reads the raw keys
// back as f32.  Built with --use_fast_math like ggml-cuda, so the quantization is quantize_f32_q8_0_block (ggml/src/ggml-cuda/cpy-utils.cuh) expression for
// expression; max |x| is exact in any order.  Row: 256 values = 8 ggml block_q8_0 of 34 bytes (fp16 d, 32 int8): raw key in blocks 0..3, pooled key in 4..7.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace fle_basalt_q8 {
namespace {

constexpr int ID = 128;    // indexer key width
constexpr int BLK = 34;    // sizeof(block_q8_0)

// one value of a 32-value group (one warp, lane = element)
__device__ __forceinline__ void q8_0_store(float x, int lane, unsigned char* blk) {
    float amax = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f / d : 0.0f;
    if (lane == 0) *reinterpret_cast<__half*>(blk) = __float2half(d);
    blk[2 + lane] = (unsigned char) (int8_t) roundf(x * id);
}

// 256 threads, a warp a block: the raw key of row *d_pos + t, and the pooled key of its block when the row closes it.  Rows t < d_pos[1] were computed by FLE.
__global__ void idx_cell_write_q8_kernel(const float* __restrict__ raw, const float* __restrict__ pooled_base, unsigned char* __restrict__ dst_base, long long row_bytes,
                                         const int32_t* __restrict__ d_pos, int t) {
    if (t < d_pos[1]) return;
    const int e = threadIdx.x;
    const long long pos = (long long) d_pos[0] + t;
    unsigned char* row = dst_base + pos * row_bytes;
    if (e < ID) q8_0_store(raw[e], e & 31, row + (e >> 5) * BLK);
    else if (pos % 4 == 3) q8_0_store(pooled_base[(pos / 4) * (long long) ID + (e - ID)], e & 31, row + (e >> 5) * BLK);
}

// Prefill stage 1b (prompt rows): row t (t0 + blockIdx.x) of [T][128] raw keys into cell pos0 + t, and the pooled key of its block when the row closes it.
// The same expressions as idx_cell_write_q8_kernel, one block of 256 threads a row (whole warps take the pooled half or skip it).
__global__ void idx_cells_write_q8_kernel(const float* __restrict__ raw, const float* __restrict__ pooled_base, unsigned char* __restrict__ dst_base, long long row_bytes,
                                          long long pos0, int t0) {
    const int t = t0 + (int) blockIdx.x;
    const int e = threadIdx.x;
    const long long pos = pos0 + t;
    unsigned char* row = dst_base + pos * row_bytes;
    if (e < ID) q8_0_store(raw[(long long) t * ID + e], e & 31, row + (e >> 5) * BLK);
    else if (pos % 4 == 3) q8_0_store(pooled_base[(pos / 4) * (long long) ID + (e - ID)], e & 31, row + (e >> 5) * BLK);
}

// idx_cell_write_q8_kernel for all rows of a decode window in one launch, a block a row (FLE_BASALT_QSA_FENSTER, bit 1): the position from the device word as there
__global__ void idx_cells_write_q8_dev_kernel(const float* __restrict__ raw, const float* __restrict__ pooled_base, unsigned char* __restrict__ dst_base, long long row_bytes,
                                              const int32_t* __restrict__ d_pos) {
    const int t = (int) blockIdx.x;
    if (t < d_pos[1]) return;
    const int e = threadIdx.x;
    const long long pos = (long long) d_pos[0] + t;
    unsigned char* row = dst_base + pos * row_bytes;
    if (e < ID) q8_0_store(raw[(long long) t * ID + e], e & 31, row + (e >> 5) * BLK);
    else if (pos % 4 == 3) q8_0_store(pooled_base[(pos / 4) * (long long) ID + (e - ID)], e & 31, row + (e >> 5) * BLK);
}

// the raw halves of cells 0..n-1 as f32 [n][128] (d * q, exact in f32)
__global__ void idx_raw_q8_to_f32_kernel(const unsigned char* __restrict__ src, long long row_bytes, float* __restrict__ dst, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * ID) return;
    const long long cell = i / ID;
    const int e = (int) (i % ID);
    const unsigned char* blk = src + cell * row_bytes + (e >> 5) * BLK;
    dst[i] = __half2float(*reinterpret_cast<const __half*>(blk)) * (float) (int8_t) blk[2 + (e & 31)];
}

}  // namespace

void idx_cell_write_q8(const float* raw, const float* pooled_base, void* dst_base, long long row_bytes, const int32_t* d_pos, int t, cudaStream_t s) {
    idx_cell_write_q8_kernel<<<1, 2 * ID, 0, s>>>(raw, pooled_base, (unsigned char*) dst_base, row_bytes, d_pos, t);
}

void idx_cells_write_q8_dev(const float* raw, const float* pooled_base, void* dst_base, long long row_bytes, const int32_t* d_pos, int T, cudaStream_t s) {
    if (T > 0) idx_cells_write_q8_dev_kernel<<<(unsigned) T, 2 * ID, 0, s>>>(raw, pooled_base, (unsigned char*) dst_base, row_bytes, d_pos);
}

void idx_cells_write_q8(const float* raw, const float* pooled_base, void* dst_base, long long row_bytes, long long pos0, int t0, int T, cudaStream_t s) {
    if (T > t0) idx_cells_write_q8_kernel<<<(unsigned) (T - t0), 2 * ID, 0, s>>>(raw, pooled_base, (unsigned char*) dst_base, row_bytes, pos0, t0);
}

void idx_raw_q8(const void* src, long long row_bytes, float* dst, long long n, cudaStream_t s) {
    if (n <= 0) return;
    idx_raw_q8_to_f32_kernel<<<(unsigned) ((n * ID + 255) / 256), 256, 0, s>>>((const unsigned char*) src, row_bytes, dst, n);
}

}  // namespace fle_basalt_q8
