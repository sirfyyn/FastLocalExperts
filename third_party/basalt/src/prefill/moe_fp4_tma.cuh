// Adapted from Basalt src/prefill/moe_fp4_tma.cuh @ cad2bacd (v0.10.0) (Apache-2.0 sections: Infernix / ninfer, see THIRD_PARTY_LICENSES;
// the rest MIT, Copyright (c) 2026 Jesús Gulfo).  FLE: stacked expert tensors, the scale table and the two-term activations (see namespace tma).
// ===== BEGIN Apache-2.0 section (Infernix grouped NVFP4 GEMM, ninfer NVFP4 expert TMA kernels, via Basalt) =====
// src/prefill/moe_fp4_tma.cuh - the TMA expert batch of moe_fp4.cu (namespace tma): a producer warp beside eight
// consumer warps, the tensor maps, the persistent task walk and the launch.  FLE: over FLE's stacked expert tensors.
#pragma once

#include "moe_fp4_common.cuh"
#include "basalt/prefill/fp8_rows.cuh"   // FLE

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::prefill::fp4 {
namespace {
// ------------------------------------------------------------------- TMA expert batch (Qwen4-35B-A3B widths)
// The schedule of NInfer's shape-specialised NVFP4 expert kernel (h2048_i512_e256_k8, src/ops/moe/kernels/cuda/
// block_scaled/nvfp4/rtx5090/tma.cuh and h2048_tma.cu): a producer warp beside eight consumer warps over a two-stage
// mbarrier full/empty pipeline, the weight tile by TMA (K 256 a stage), persistent blocks that walk the layer's tiles
// with the producer running ahead into the next tile while the consumers store the last, the gate/up tile 128 tokens
// x 64 gate rows x the same 64 up rows, the down tile 128 tokens x 128 rows leaving through a per-warp staging tile.
// Adapted to the pack: a weight row's stage is four in-place NVFP4 blocks (scales then codes, 144 bytes, one TMA box
// per row run, one tensor map per expert), the activations are the token planes (gathered per row by cp.async) and the
// tiled H planes, and every output keeps the plain kernels' MMA chain over K, so the products are the same bits.
//
// FLE: the experts are not blobs but three stacked tensors (blk.N.ffn_{gate,up,down}_exps, expert e's rows at base + e * stride, no scale tail
// behind an expert).  One tensor map covers a whole stacked tensor - a map's extent may be 2^31 rows, its base 16-byte aligned, its row stride a
// multiple of 16 bytes (CUDA Driver API, cuTensorMapEncodeTiled) - and the producer adds the expert's first row to the row coordinate (.s32, PTX
// ISA cp.async.bulk.tensor).  So gate and up are two maps, not two times 256, every expert of a layer goes into one launch, and the parameters stay
// near 0.4 KB (upstream: 17 KB for 128 experts with one map each; NVIDIA's limit is 32,764 bytes since CUDA 12.1, two maps an expert would pass it).
// The matrix scales come from a device table [n][4] {s_gate, s_up, s_down, 0} instead of the blob's tail.
// FLE_BASALT_PROMPT_D8: the down rows as E4M3 codes with a scale byte per 32 values, a warp's rows, so that the consumer warps need not meet for a maximum.
//
// FLE: TM = 2, the activations as two FP4 terms (Basalt's `two` planes, about 8 bits): a stage then holds 128 columns of both terms (as many bytes as
// 256 columns of one) and the weights of 256 columns come with every second stage, so the shared memory is the same: 99 KB is a block's limit on
// compute capability 12.0 (NVIDIA, Blackwell tuning guide), and both terms of 256 columns would need 156 KB.  The weight buffer of stage s / 2 is
// filled again when the consumers have left stage s - 2; they read it in the stages s - 4 and s - 3, so `empty` covers it too.
// Adapted from NInfer (Neroued and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
namespace tma {

constexpr int kStep = 256;                      // K values a stage
constexpr int kStepBytes = kStep / 64 * 36;     // a weight row's four blocks of one stage
constexpr int kStages = 2;

constexpr int kGateTiles = 3;   // 64-token tiles a gate/up block (the down keeps two)

template <bool GATE> struct Shape {
    static constexpr int bt = GATE ? kGateTiles : 2;   // 64-token tiles a block
    static constexpr int kCols = bt * kTileTokens;     // tokens a block
    static constexpr int kAStageBytes = 2 * bt * kAStage;   // [k-tile of the stage][token tile][4608]
    static constexpr int features = GATE ? 64 : 128;   // weight rows per branch
    static constexpr int branches = GATE ? 2 : 1;
    static constexpr int row_warps = GATE ? 2 : 4, token_warps = GATE ? kGateTiles * 2 : 2;
    static constexpr int warps = row_warps * token_warps, threads = (warps + 1) * 32;
    static constexpr int warp_cols = kCols / token_warps, warp_feat = features / row_warps;
    static constexpr int mt = warp_cols / 16, nt = warp_feat / 8;
    static constexpr int b_bytes = branches * features * kStepBytes;
    // GATE: the stage's token scales [token][16] (one 16-byte read a row), after the weights
    static constexpr int s_bytes = GATE ? kCols * 16 : 0;
    static constexpr int stage = kAStageBytes + b_bytes + s_bytes;
    static constexpr int epi_stride = warp_feat + 4;
    static constexpr int epi = GATE ? 0 : 16 * epi_stride * warps * (int) sizeof(float);
    static constexpr int smem = kStages * stage + epi + 2 * kStages * 8;
};

// The maps as kernel-argument bytes at the 64-byte boundary the hardware needs: CUtensorMap's own alignment is stricter
// than a by-value argument can carry on every host compiler (MSVC)
struct alignas(64) MapBytes {
    unsigned long long w[16];
};
static_assert(sizeof(MapBytes) == sizeof(CUtensorMap), "a map argument is the descriptor's size");

struct Maps {
    MapBytes w[2];   // GATE: the gate tensor, the up tensor; down: the down tensor
};
static_assert(sizeof(CUtensorMap) == 16 * sizeof(unsigned long long), "a map slot is the descriptor's size");

struct Args {
    int n, rows, k;
    int erows[2];               // rows from one expert to the next in each map
    const float* scale;         // GATE: [n][4] matrix scales {s_gate, s_up, s_down, 0}
    const uint8_t* a4;      // GATE: token codes; down: tiled H planes
    const uint8_t* a4s;     // GATE: token scales
    const float* gs;
    const int32_t* bounds;
    const int32_t* tile_off;
    const int32_t* blk_off;     // the down's two-tile blocks
    const int32_t* blk_gate;    // the gate/up's blocks of kGateTiles tiles
    const int32_t* ids;
    uint16_t* h;
    float* dm;
    int64_t ld;
    uint16_t* dm16;           // down: BF16 rows, else FP32 rows in dm
    uint8_t *dm8, *ds8;       // FLE: down: E4M3 codes and scale bytes (fp8_rows.cuh) in place of both
};

// FLE: a down row's values f .. f + 3 of one 32-value group as codes; the group's eight lanes (lane & ~7 .. | 7, r4 = 4 (lane & 7)) call it together, and every lane of
// the warp calls it (store = false: a padded row), because the group's maximum goes through the warp's shuffles.  codes / scale: the group's places.
__device__ __forceinline__ void store_row8(const float4 v, int r4, bool store, uint8_t* codes, uint8_t* scale) {
    uint32_t m = max(max(fp8r::mag_bits(v.x), fp8r::mag_bits(v.y)), max(fp8r::mag_bits(v.z), fp8r::mag_bits(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (!store) return;
    const uint32_t s = fp8r::scale_byte(m);
    const float iv = fp8r::inv(s);
    *reinterpret_cast<uint32_t*>(codes + r4) = fp8r::code2(v.x, v.y, iv) | (fp8r::code2(v.z, v.w, iv) << 16);
    if (r4 == 0) *scale = (uint8_t) s;
}

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_loop_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n"
                 :
                 : "r"(smem_addr(b)), "r"(phase), "r"(0x989680u)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
// the barrier's arrival once every cp.async this thread issued has landed
__device__ __forceinline__ void cp_arrive(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(bar))
                 : "memory");
}

// A stage's generic-proxy reads ordered before its async-proxy refill
__device__ __forceinline__ void fence_reads() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

template <bool GATE, int TM, bool R8 = false>   // R8 (FLE, down): the rows as E4M3 codes
__global__ __launch_bounds__(Shape<GATE>::threads, 1) void kernel(const __grid_constant__ Maps maps,
                                                                  const __grid_constant__ Args a) {
    using S = Shape<GATE>;
    const int row_tiles = a.rows / S::features;
    const int32_t* const bo = GATE ? a.blk_gate : a.blk_off;
    const int b0 = bo[0];
    const int tasks = (bo[a.n] - b0) * row_tiles;
    if ((int) blockIdx.x >= tasks) return;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + kStages * S::stage + S::epi);
    uint64_t* empty = full + kStages;
    const int steps = a.k / kStep * TM;   // TM 2: a stage is 128 columns of both terms
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(full + s, 33);   // the producer's 32 cp.async arrivals and the TMA bytes' arrival
            mbar_init(empty + s, S::warps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // task -> expert j, its block tp, the row tile rb (row tiles of one block run together: they share its activations)
    auto job = [&](int task, int& j, int& tp, int& rb) {
        const int y = b0 + task / row_tiles;
        rb = task % row_tiles;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (bo[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - bo[lo];
    };
    const size_t tile_stride = (size_t) (a.k / kKTile * TM) * kAStage;

    if (warp == 0) {   // producer
        int step = 0;
        for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
            int j, tp, rb;
            job(task, j, tp, rb);
            const int row0 = a.bounds[j], cnt = a.bounds[j + 1] - row0, first = tp * S::kCols;
            const int ntiles = min(S::bt, (cnt - first + kTileTokens - 1) / kTileTokens);
            // GATE: a lane pair copies whole 32-byte sectors of a row's codes (row (lane >> 1) + 16 i, the lane's
            // 16-byte half lane & 1); a lane copies the scales of row lane + 32 i
            int ctok[S::bt * 4] = {};
            const uint8_t* scale[S::bt * 2] = {};
            const uint8_t* a_src = nullptr;
            if constexpr (GATE) {
                // a padded row reads the block's first token: its outputs are never stored
#pragma unroll
                for (int i = 0; i < S::bt * 4; ++i) {
                    const int r = (lane >> 1) + 16 * i;
                    ctok[i] = a.ids[row0 + first + (first + r < cnt ? r : 0)];
                }
#pragma unroll
                for (int i = 0; i < S::bt * 2; ++i) {
                    const int r = lane + 32 * i;
                    const int tok = a.ids[row0 + first + (first + r < cnt ? r : 0)];
                    scale[i] = a.a4s + (size_t) tok * (size_t) (a.k / 16 * TM);
                }
            } else {
                a_src = a.a4 + (size_t) (a.tile_off[j] + S::bt * tp) * tile_stride;
            }
            for (int kt = 0; kt < steps; ++kt, ++step) {
                const int stage = step % kStages;
                mbar_wait(empty + stage, ((step / kStages) & 1) ^ 1);
                uint8_t* as = smem + stage * S::stage;
                [[maybe_unused]] uint8_t* bs = as + S::kAStageBytes;
                if (lane == 0) {
                    if (TM == 1 || kt % TM == 0) {
                        uint8_t* ws = smem + (step / TM) % kStages * S::stage + S::kAStageBytes;
                        mbar_expect_tx(full + stage, S::b_bytes);
#pragma unroll
                        for (int b = 0; b < S::branches; ++b)
                            tma_load_2d(ws + b * S::features * kStepBytes, reinterpret_cast<const CUtensorMap*>(&maps.w[b]), kt / TM * kStepBytes,
                                        j * a.erows[b] + rb * S::features, full + stage);
                    } else {
                        mbar_arrive(full + stage);   // no weights with this stage: the barrier's 33rd arrival
                    }
                }
                if constexpr (GATE) {
                    // a row's code bytes of the stage as four sectors: sector v holds 16-byte chunks 2 (v % 2) and 2 (v % 2) + 1 of k-tile v / 2
#pragma unroll
                    for (int i = 0; i < S::bt * 4; ++i) {
                        const int r = (lane >> 1) + 16 * i;
                        if (r >= ntiles * kTileTokens) continue;
                        const int q = r % kTileTokens;
                        const uint8_t* src = a.a4 + (size_t) ctok[i] * (size_t) (a.k / 2 * TM) + (size_t) kt * (kStep / 2) + 16 * (lane & 1);
#pragma unroll
                        for (int v = 0; v < 4; ++v) {
                            const int u = v >> 1, c = 2 * (v & 1) + (lane & 1);
                            uint8_t* dst = as + (u * S::bt + r / kTileTokens) * kAStage;
                            cp_async16(dst + q * 64 + ((c ^ ((q >> 1) & 3)) << 4), src + 32 * v);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < S::bt * 2; ++i) {
                        const int r = lane + 32 * i;
                        if (r < ntiles * kTileTokens) cp_async16(bs + S::b_bytes + r * 16, scale[i] + (size_t) kt * 16);
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        const int ka = 2 * kt + u;
                        for (int c = lane; c < ntiles * (kAStage / 16); c += 32) {
                            const int tt = c / (kAStage / 16), off = c % (kAStage / 16);
                            cp_async16(as + (u * S::bt + tt) * kAStage + 16 * off,
                                       a_src + tt * tile_stride + (size_t) ka * kAStage + 16 * off);
                        }
                    }
                }
                cp_arrive(full + stage);
            }
        }
        return;
    }

    // consumers
    const int cw = warp - 1, warp_m = cw / S::row_warps, warp_n = cw % S::row_warps;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const int col_begin = warp_m * S::warp_cols;
    int step = 0;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        int j, tp, rb;
        job(task, j, tp, rb);
        const int row0 = a.bounds[j], cnt = a.bounds[j + 1] - row0, first = tp * S::kCols;
        const int columns = min(S::kCols, cnt - first);
        float acc[S::mt][S::branches][S::nt][4] = {};
        for (int kt = 0; kt < steps; ++kt, ++step) {
            const int stage = step % kStages;
            mbar_wait(full + stage, (step / kStages) & 1);
            if (col_begin < columns) {
                const uint8_t* as0 = smem + stage * S::stage;
                const uint8_t* ts = as0 + S::kAStageBytes + S::b_bytes;                               // GATE: the stage's token scales
                const uint8_t* bs = smem + (step / TM) % kStages * S::stage + S::kAStageBytes;         // the weights (TM 1: this stage's)
#pragma unroll
                for (int hh = 0; hh < kStep / 64 / TM; ++hh) {   // 64 columns of the stage; k-tile u of it: TM 1 columns 128 u.., TM 2 term u
                    const int s = hh & 1, wb = TM == 1 ? hh : kt % TM * (kStep / 64 / TM) + hh;
                    unsigned af[TM][S::mt][4], asc[TM][S::mt];
                    [[maybe_unused]] unsigned wr[TM == 1 ? 1 : S::branches][TM == 1 ? 1 : S::nt][3];
#pragma unroll
                    for (int t = 0; t < TM; ++t)
#pragma unroll
                    for (int m = 0; m < S::mt; ++m) {
                        const int u = TM == 1 ? hh >> 1 : t;
                        const int base = col_begin + m * 16;
                        if (base >= columns) continue;
                        const uint8_t* as = as0 + (u * S::bt + base / kTileTokens) * kAStage;
                        const int q0 = base % kTileTokens, row = q0 + a_row;
                        ldmatrix_x4(af[t][m][0], af[t][m][1], af[t][m][2], af[t][m][3], smem_addr(as + row * 64 + swz(row, s * 32 + a_col)));
                        if constexpr (GATE) asc[t][m] = *(const uint32_t*) (ts + (base + sfa_row) * 16 + u * 8 + 4 * s);
                        else asc[t][m] = *(const uint32_t*) (as + kACodeBytes + (q0 + sfa_row) * 8 + 4 * s);
                    }
#pragma unroll
                    for (int b = 0; b < S::branches; ++b)
#pragma unroll
                        for (int n = 0; n < S::nt; ++n) {
                            const uint8_t* p = bs + (b * S::features + warp_n * S::warp_feat + n * 8 + group) * kStepBytes + wb * 36;
                            const unsigned w0 = *(const uint32_t*) (p + 4 + 4 * tig);
                            const unsigned w1 = *(const uint32_t*) (p + 20 + 4 * tig);
                            // scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0
                            const unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                            const unsigned sb = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
                            if constexpr (TM == 1) {
#pragma unroll
                                for (int m = 0; m < S::mt; ++m)
                                    if (col_begin + m * 16 < columns) mma_fp4(acc[m][b][n], af[0][m], w0, w1, asc[0][m], sb);
                            } else {
                                wr[b][n][0] = w0; wr[b][n][1] = w1; wr[b][n][2] = sb;
                            }
                        }
                    // two terms: all products of one before the next, so that no MMA waits for the one just issued on its accumulator
                    if constexpr (TM > 1) {
#pragma unroll
                        for (int t = 0; t < TM; ++t)
#pragma unroll
                            for (int b = 0; b < S::branches; ++b)
#pragma unroll
                                for (int n = 0; n < S::nt; ++n)
#pragma unroll
                                    for (int m = 0; m < S::mt; ++m)
                                        if (col_begin + m * 16 < columns) mma_fp4(acc[m][b][n], af[t][m], wr[b][n][0], wr[b][n][1], asc[t][m], wr[b][n][2]);
                    }
                }
            }
            fence_reads();
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + stage);
        }
        if (col_begin >= columns) continue;
        if constexpr (GATE) {
            const float4 tail = reinterpret_cast<const float4*>(a.scale)[j];
#pragma unroll
            for (int m = 0; m < S::mt; ++m)
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int col = col_begin + m * 16 + group + 8 * p;
                    if (col >= columns) continue;
                    const int64_t row = row0 + first + col;
                    const float g = a.gs[a.ids[row]];
                    uint16_t* out = a.h + row * a.ld + rb * S::features + warp_n * S::warp_feat + 2 * tig;
#pragma unroll
                    for (int n = 0; n < S::nt; ++n) {
                        const float v0 = swiglu_tail(__fmul_rn(acc[m][0][n][2 * p], g), __fmul_rn(acc[m][1][n][2 * p], g), tail);
                        const float v1 = swiglu_tail(__fmul_rn(acc[m][0][n][2 * p + 1], g), __fmul_rn(acc[m][1][n][2 * p + 1], g), tail);
                        const __nv_bfloat162 bf2 = __floats2bfloat162_rn(v0, v1);
                        *reinterpret_cast<uint32_t*>(out + 8 * n) = *reinterpret_cast<const uint32_t*>(&bf2);
                    }
                }
        } else {
            // one warp stages 16 tokens at a time and stores whole 16-byte runs of each output row
            float* tile = reinterpret_cast<float*>(smem + kStages * S::stage) + cw * 16 * S::epi_stride;
            const int64_t tile0 = (int64_t) a.tile_off[j] + S::bt * tp;
#pragma unroll
            for (int m = 0; m < S::mt; ++m) {
                const int base = col_begin + m * 16;
                if (base >= columns) break;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int fc = group + 8 * p, col = base + fc;
                    const float g = col < columns ? a.gs[(tile0 + col / kTileTokens) * kTileTokens + col % kTileTokens] : 0.0f;
#pragma unroll
                    for (int n = 0; n < S::nt; ++n)
                        *reinterpret_cast<float2*>(tile + fc * S::epi_stride + n * 8 + 2 * tig) =
                            make_float2(acc[m][0][n][2 * p] * g, acc[m][0][n][2 * p + 1] * g);
                }
                __syncwarp();
#pragma unroll
                for (int idx = lane; idx < 16 * (S::warp_feat / 4); idx += 32) {
                    const int lc = idx / (S::warp_feat / 4), r4 = (idx % (S::warp_feat / 4)) * 4;
                    const int col = base + lc;
                    if constexpr (R8) {   // FLE: before the test below, which part of a warp may leave
                        static_assert(S::warp_feat == fp8r::kGroup, "a warp's rows are one scale group");
                        const int64_t r8 = row0 + first + col;
                        const int f8 = rb * S::features + warp_n * S::warp_feat;
                        store_row8(*reinterpret_cast<const float4*>(tile + lc * S::epi_stride + r4), r4, col < columns, a.dm8 + r8 * a.ld + f8,
                                   a.ds8 + (r8 * a.ld + f8) / fp8r::kGroup);
                        continue;
                    }
                    if (col >= columns) continue;
                    const int64_t row = row0 + first + col;
                    const int f = rb * S::features + warp_n * S::warp_feat + r4;
                    const float4 v = *reinterpret_cast<const float4*>(tile + lc * S::epi_stride + r4);
                    if (a.dm16) {
                        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
                        *reinterpret_cast<uint2*>(a.dm16 + row * a.ld + f) =
                            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
                    } else {
                        *reinterpret_cast<float4*>(a.dm + row * a.ld + f) = v;
                    }
                }
                __syncwarp();
            }
        }
    }
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

// widths the TMA kernels take: whole stages, 16-byte weight rows
bool fits(int n_embd, int ff) { return n_embd % kStep == 0 && ff % kStep == 0 && ff % 64 == 0 && n_embd % 128 == 0; }

// FLE: one map over a whole stacked tensor of n experts, `erows` rows of k values apart
void encode(MapBytes& m, const uint8_t* base, int k, int64_t rows, int box_rows, bool l2_128) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) throw std::runtime_error("prefill fp4: cuTensorMapEncodeTiled is unavailable");
    if (base == nullptr || ((uintptr_t) base & 15u) != 0) throw std::runtime_error("prefill fp4: an expert tensor is null or not 16-byte aligned");
    const uint64_t row_bytes = (uint64_t) k / 64 * 36;
    const cuuint64_t dim[2] = {row_bytes, (cuuint64_t) rows}, str[1] = {row_bytes};
    const cuuint32_t box[2] = {(cuuint32_t) kStepBytes, (cuuint32_t) box_rows}, es[2] = {1, 1};
    CUtensorMap t{};   // (the type carries its own alignment, at least the 64 bytes the encoder asks for)
    const CUresult enc = f(&t, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(base), dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                           CU_TENSOR_MAP_SWIZZLE_NONE, l2_128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (enc != CUDA_SUCCESS) throw std::runtime_error("prefill fp4: cuTensorMapEncodeTiled failed (CUresult " + std::to_string((int) enc) + ")");
    std::memcpy(&m, &t, sizeof m);
}

// One product of the batch over the tensors w[0..branches), expert e's rows from row e * a.erows[b]
template <bool GATE, int TM, bool R8 = false> void launch(const Args& a, const uint8_t* const (&w)[2], int64_t total_rows, cudaStream_t s) {
    using S = Shape<GATE>;
    if constexpr (!GATE && !R8) {
        if (a.dm8 != nullptr) {   // FLE
            launch<GATE, TM, true>(a, w, total_rows, s);
            return;
        }
    }
    static_assert(S::smem <= 99 * 1024, "a block's shared memory on compute capability 12.0");
    static_assert(sizeof(Maps) + sizeof(Args) <= 4096, "the maps are per tensor, not per expert");
    Maps maps{};
    for (int b = 0; b < S::branches; ++b) encode(maps.w[b], w[b], a.k, (int64_t) a.erows[b] * a.n, S::features, GATE);
    static std::atomic<int> sms[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (sms[dev].load(std::memory_order_acquire) == 0) {
        ck(cudaFuncSetAttribute(kernel<GATE, TM, R8>, cudaFuncAttributeMaxDynamicSharedMemorySize, S::smem), "smem");
        int c = 0;
        ck(cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev), "sm count");
        sms[dev].store(c, std::memory_order_release);
    }
    const int64_t tasks = max_blocks(total_rows, a.n) * (a.rows / S::features);
    const unsigned grid = (unsigned) std::min<int64_t>(tasks, sms[dev].load(std::memory_order_acquire));
    kernel<GATE, TM, R8><<<grid, S::threads, S::smem, s>>>(maps, a);
    ck(cudaGetLastError(), "tma expert gemm");
}

}  // namespace tma
}  // namespace
}  // namespace basalt::prefill::fp4
// ===== END Apache-2.0 section =====
