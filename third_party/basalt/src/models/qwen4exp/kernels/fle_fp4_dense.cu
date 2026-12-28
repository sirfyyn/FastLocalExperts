// src/models/qwen4exp/kernels/fle_fp4_dense.cu - FLE code (MIT like the rest of FLE): a dense projection given as NVFP4 rows, see fle_fp4_dense.hpp.
//
// One block a tile of 16 rows: the whole tile comes into shared memory with one bulk copy a row, requested before the grid dependency wait (weights are constant), then 8 warps take the
// 512-value chunks as the GDN middle's projection pair does (warp w: the chunks w / 4, w / 4 + 2, .., half super-block w % 4) and their sums are added in a fixed order.
// Its own translation unit with the device code of dense_tc.cu, as the mid chain's.  Built WITHOUT fast math, like it.
#define FZ_DEV_ONLY
#include "dense_tc.cu"
#include "fle_fp4_rows.cuh"
#include "basalt/models/qwen4exp/kernels/fle_fp4_dense.hpp"

namespace basalt::kernels {
namespace {

template <int K> constexpr int kFp4Zeile = K / 256 * kFp4RowSb;
template <int K> constexpr int kFp4Smem = 128 + 8 * 16 * kMaxCols * 4 + 16 * one_row_stride(kFp4Zeile<K>);

template <int K>
__global__ void __launch_bounds__(256) fp4_dense_kernel(const uint8_t* w, float scale, const uint8_t* x, float* y, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int RB = kFp4Zeile<K>, RS = one_row_stride(RB), NX = K / 1024, CB = 2 * kFp4RowSb, NB32 = K / 32;
    extern __shared__ __align__(128) uint8_t smem[];
    float* red = reinterpret_cast<float*>(smem + 128);   // [warp][row][column]
    uint8_t* tile = smem + 128 + 8 * 16 * kMaxCols * 4;
    const uint32_t bb = (uint32_t) __cvta_generic_to_shared(smem);
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, hb = wp & 3, n = hb & 1;
    const int row0 = (int) blockIdx.x * 16;
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n fence.mbarrier_init.release.cluster;" ::"r"(bb) : "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bb), "r"((uint32_t) (16 * RB)) : "memory");
        uint64_t pol;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        const uint32_t sb = (uint32_t) __cvta_generic_to_shared(tile);
        for (int r = 0; r < 16; ++r)
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                         ::"r"(sb + (uint32_t) (r * RS)), "l"(w + (size_t) (row0 + r) * RB), "r"((uint32_t) RB), "r"(bb), "l"(pol) : "memory");
    }
    __syncthreads();
    pdl_wait();
    pdl_launch_dependents();
    XFrag xs[NX];
#pragma unroll
    for (int j = 0; j < NX; ++j)
#pragma unroll
        for (int k4 = 0; k4 < 4; ++k4) {
            const int k = 16 * ((wp >> 2) + 2 * j) + 4 * hb + k4;
            const uint8_t* xb = x + ((size_t) (g < ncols ? g : 0) * NB32 + k) * kQ81;
            const uint32_t b0 = ld32(xb + 4 + 4 * t), b1 = ld32(xb + 20 + 4 * t);
            xs[j].b0[k4] = g < ncols ? b0 : 0u;
            xs[j].b1[k4] = g < ncols ? b1 : 0u;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int col = 2 * t + e;
                const float d = __half2float(*reinterpret_cast<const __half*>(x + ((size_t) (col < ncols ? col : 0) * NB32 + k) * kQ81));
                xs[j].d8[k4][e] = col < ncols ? d : 0.0f;
            }
        }
    {
        uint32_t done = 0;
        do {
            asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(done) : "r"(bb) : "memory");
        } while (!done);
    }
    const uint8_t* rowA = tile + g * RS + (hb >> 1) * kFp4RowSb;
    const uint8_t* rowB = rowA + 8 * RS;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < NX; ++j) {
        const int c = (wp >> 2) + 2 * j;
        const uint8_t* const p[2] = {rowA + c * CB, rowB + c * CB};
        half_sb_terms<kFleFp4Row>(acc, p, n, t, xs[j], 0u, 0u, 0u, 0u);
    }
    float* rw = red + wp * 16 * kMaxCols;
    rw[g * kMaxCols + 2 * t] = acc[0];
    rw[g * kMaxCols + 2 * t + 1] = acc[1];
    rw[(g + 8) * kMaxCols + 2 * t] = acc[2];
    rw[(g + 8) * kMaxCols + 2 * t + 1] = acc[3];
    __syncthreads();
    if (tid < 16 * kMaxCols) {
        const int row = tid / kMaxCols, col = tid % kMaxCols;
        if (col < ncols) {
            const float* rr = red + tid;
            constexpr int WS = 16 * kMaxCols;   // one warp's sums
            const float v = ((rr[0] + rr[4 * WS]) + (rr[WS] + rr[5 * WS])) + ((rr[2 * WS] + rr[6 * WS]) + (rr[3 * WS] + rr[7 * WS]));
            y[(size_t) col * n_out + row0 + row] = __fmul_rn(v, scale);
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

template <int K>
void starten(const void* w, float scale, const void* xq, float* y, int n_out, int T, cudaStream_t s) {
    launch_pdl(fp4_dense_kernel<K>, dim3((unsigned) (n_out / 16)), dim3(256), (size_t) kFp4Smem<K>, s, (const uint8_t*) w, scale, (const uint8_t*) xq, y, n_out, T);
}

}  // namespace

bool fp4_dense_supported(int n_in, int n_out, int T, const void* w) {
    return w != nullptr && (n_in == 2048 || n_in == 4096) && n_out > 0 && n_out % 16 == 0 && T >= 1 && T <= kMaxCols && ((uintptr_t) w & 15) == 0;
}

void fp4_dense(const void* w, float scale, const void* xq, float* y, int n_in, int n_out, int T, void* stream) {
    if (!fp4_dense_supported(n_in, n_out, T, w)) {
        basalt::log::error("basalt", "fp4_dense: unsupported shape %d x %d, %d rows", n_in, n_out, T);
        std::exit(1);
    }
    if (n_in == 2048) starten<2048>(w, scale, xq, y, n_out, T, (cudaStream_t) stream);
    else starten<4096>(w, scale, xq, y, n_out, T, (cudaStream_t) stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fp4_dense: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
