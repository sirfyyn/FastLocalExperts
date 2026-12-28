// FLE code after Basalt src/prefill/moe_fp4_tma.cuh @ cad2bacd (v0.10.0) (Apache-2.0 sections: Infernix / ninfer, see THIRD_PARTY_LICENSES; the rest MIT,
// Copyright (c) 2026 Jesús Gulfo): the prompt's NVFP4 experts with a second weight term (basalt/kernels/fle_fp4_rest.hpp).
// ===== BEGIN Apache-2.0 section (Infernix grouped NVFP4 GEMM, ninfer NVFP4 expert TMA kernels, via Basalt) =====
// src/prefill/moe_fp4_tma_rest.cuh - moe_fp4_tma.cuh's kernels for the products of a layer that carries fields.  Weight = first term + second term / 4, both
// E2M1 under the same UE4M3 scale bytes, so the second product reuses the activation fragments and their scale words; its codes are made from the code
// word and the fields (rest::second_codes), its scale bytes from the first term's (rest::quarter_scales: exponent - 2), all with integer instructions,
// and it sums into the same accumulators (accumulators of its own, added as acc + acc2 / 4, made the compiler spill registers).
// With two-term activations (TM 2) the second weight term is multiplied by the first activation term only: the product left out is second term x
// second term, two roundings' leftovers multiplied, below the error either of them leaves alone.
//
// A task of an expert without a slot runs the first product only.  Shared memory (99 KB a block, compute capability 12.0): a stage holds the rows'
// fields beside their weights, 64 bytes a row, so the gate/up block is two token tiles wide here instead of three (blk_off instead of blk_gate) and the
// down kernel's staging tile holds 8 tokens at a time instead of 16.
#pragma once

#include "basalt/kernels/fle_fp4_rest.hpp"
#include "moe_fp4_tma.cuh"

namespace basalt::prefill::fp4 {
namespace {
namespace tma {

namespace rs = basalt::kernels::rest;

constexpr int kRestBytes = kStep / 64 * rs::kBlockBytes;   // a weight row's fields of one stage

// the down kernels here write E4M3 rows too (Args::dm8, FLE_BASALT_PROMPT_D8): moe_fp4.cu's stacked_down8 asks for this name
#define FLE_FP4_REST_D8 1
template <bool GATE> struct RestShape {
    static constexpr int bt = 2;                       // 64-token tiles a block
    static constexpr int kCols = bt * kTileTokens;
    static constexpr int kAStageBytes = 2 * bt * kAStage;
    static constexpr int features = Shape<GATE>::features, branches = Shape<GATE>::branches;
    static constexpr int row_warps = Shape<GATE>::row_warps, token_warps = GATE ? bt * 2 : 2;
    static constexpr int warps = row_warps * token_warps, threads = (warps + 1) * 32;
    static constexpr int warp_cols = kCols / token_warps, warp_feat = features / row_warps;
    static constexpr int mt = warp_cols / 16, nt = warp_feat / 8;
    static constexpr int b_bytes = branches * features * kStepBytes;
    static constexpr int r_role = features * kRestBytes;        // one role's fields in a stage
    static constexpr int s_bytes = GATE ? kCols * 16 : 0;
    static constexpr int r_at = kAStageBytes + b_bytes + s_bytes;
    static constexpr int stage = r_at + branches * r_role;
    static constexpr int epi_stride = warp_feat + 4;
    static constexpr int epi = GATE ? 0 : 8 * epi_stride * warps * (int) sizeof(float);
    static constexpr int smem = kStages * stage + epi + 2 * kStages * 8;
};

struct RestArgs {
    const int32_t* slot;   // [n]: the experts' slots of this product (-1: none)
    int have;              // bit b: branch b has fields (gate, up; down: bit 0)
};

template <bool GATE, int TM>
__global__ __launch_bounds__(RestShape<GATE>::threads, 1) void kernel_rest(const __grid_constant__ Maps maps, const __grid_constant__ Maps rmaps,
                                                                           const __grid_constant__ Args a, const __grid_constant__ RestArgs ra) {
    using S = RestShape<GATE>;
    const int row_tiles = a.rows / S::features;
    const int32_t* const bo = a.blk_off;   // blocks of two token tiles, gate/up too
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
            const int slot = ra.slot[j];
            const int row0 = a.bounds[j], cnt = a.bounds[j + 1] - row0, first = tp * S::kCols;
            const int ntiles = min(S::bt, (cnt - first + kTileTokens - 1) / kTileTokens);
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
                        uint8_t* ws = smem + (step / TM) % kStages * S::stage;
                        uint32_t bytes = S::b_bytes;
                        if (slot >= 0) {
#pragma unroll
                            for (int b = 0; b < S::branches; ++b) bytes += (ra.have >> b & 1) ? S::r_role : 0;
                        }
                        mbar_expect_tx(full + stage, bytes);
#pragma unroll
                        for (int b = 0; b < S::branches; ++b)
                            tma_load_2d(ws + S::kAStageBytes + b * S::features * kStepBytes, reinterpret_cast<const CUtensorMap*>(&maps.w[b]),
                                        kt / TM * kStepBytes, j * a.erows[b] + rb * S::features, full + stage);
                        if (slot >= 0) {
#pragma unroll
                            for (int b = 0; b < S::branches; ++b)
                                if (ra.have >> b & 1)
                                    tma_load_2d(ws + S::r_at + b * S::r_role, reinterpret_cast<const CUtensorMap*>(&rmaps.w[b]), kt / TM * kRestBytes,
                                                slot * a.rows + rb * S::features, full + stage);
                        }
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
        const int have = ra.slot[j] >= 0 ? ra.have : 0;
        const int row0 = a.bounds[j], cnt = a.bounds[j + 1] - row0, first = tp * S::kCols;
        const int columns = min(S::kCols, cnt - first);
        float acc[S::mt][S::branches][S::nt][4] = {};
        for (int kt = 0; kt < steps; ++kt, ++step) {
            const int stage = step % kStages;
            mbar_wait(full + stage, (step / kStages) & 1);
            if (col_begin < columns) {
                const uint8_t* as0 = smem + stage * S::stage;
                const uint8_t* ts = as0 + S::kAStageBytes + S::b_bytes;                          // GATE: the stage's token scales
                const uint8_t* ws = smem + (step / TM) % kStages * S::stage;                      // the stage that holds the weights
                const uint8_t* bs = ws + S::kAStageBytes;
#pragma unroll
                for (int hh = 0; hh < kStep / 64 / TM; ++hh) {   // 64 columns of the stage; k-tile u of it: TM 1 columns 128 u.., TM 2 term u
                    const int s = hh & 1, wb = TM == 1 ? hh : kt % TM * (kStep / 64 / TM) + hh;
                    unsigned af[TM][S::mt][4], asc[TM][S::mt], wr[S::branches][S::nt][3];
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
                            wr[b][n][0] = *(const uint32_t*) (p + 4 + 4 * tig);
                            wr[b][n][1] = *(const uint32_t*) (p + 20 + 4 * tig);
                            // scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0
                            const unsigned v = *(const uint32_t*) p & 0x7f7f7f7fu;
                            wr[b][n][2] = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
                        }
                    // all products of one pair of terms before the next, so that no MMA waits for the one just issued on its accumulator
#pragma unroll
                    for (int t = 0; t < TM; ++t)
#pragma unroll
                        for (int b = 0; b < S::branches; ++b)
#pragma unroll
                            for (int n = 0; n < S::nt; ++n)
#pragma unroll
                                for (int m = 0; m < S::mt; ++m)
                                    if (col_begin + m * 16 < columns) mma_fp4(acc[m][b][n], af[t][m], wr[b][n][0], wr[b][n][1], asc[t][m], wr[b][n][2]);
                    // the second weight term x the first activation term.  Thread tig holds code word tig & 1 of sub-blocks tig / 2 and 2 + tig / 2
#pragma unroll
                    for (int b = 0; b < S::branches; ++b) {
                        if (!(have >> b & 1)) continue;
#pragma unroll
                        for (int n = 0; n < S::nt; ++n) {
                            const uint32_t* f = (const uint32_t*) (ws + S::r_at + b * S::r_role + (warp_n * S::warp_feat + n * 8 + group) * kRestBytes +
                                                                   wb * rs::kBlockBytes);
                            const int sh = 2 * (tig & 1);
                            const unsigned q0 = rs::second_codes(wr[b][n][0], (f[tig >> 1] >> sh) & 0x33333333u);
                            const unsigned q1 = rs::second_codes(wr[b][n][1], (f[2 + (tig >> 1)] >> sh) & 0x33333333u);
                            const unsigned s4 = rs::quarter_scales(wr[b][n][2]);
#pragma unroll
                            for (int m = 0; m < S::mt; ++m)
                                if (col_begin + m * 16 < columns) mma_fp4(acc[m][b][n], af[0][m], q0, q1, asc[0][m], s4);
                        }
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
            // one warp stages 8 tokens at a time and stores whole 16-byte runs of each output row
            float* tile = reinterpret_cast<float*>(smem + kStages * S::stage) + cw * 8 * S::epi_stride;
            const int64_t tile0 = (int64_t) a.tile_off[j] + S::bt * tp;
#pragma unroll
            for (int m = 0; m < S::mt; ++m)
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int base = col_begin + m * 16 + 8 * p;
                    if (base >= columns) break;
                    const int fc = group, col = base + fc;
                    const float g = col < columns ? a.gs[(tile0 + col / kTileTokens) * kTileTokens + col % kTileTokens] : 0.0f;
#pragma unroll
                    for (int n = 0; n < S::nt; ++n)
                        *reinterpret_cast<float2*>(tile + fc * S::epi_stride + n * 8 + 2 * tig) =
                            make_float2(acc[m][0][n][2 * p] * g, acc[m][0][n][2 * p + 1] * g);
                    __syncwarp();
#pragma unroll
                    for (int idx = lane; idx < 8 * (S::warp_feat / 4); idx += 32) {
                        const int lc = idx / (S::warp_feat / 4), r4 = (idx % (S::warp_feat / 4)) * 4;
                        const int cl = base + lc;
                        if (a.dm8) {   // before the test below, which part of a warp may leave
                            static_assert(S::warp_feat == fp8r::kGroup, "a warp's rows are one scale group");
                            const int64_t r8 = row0 + first + cl;
                            const int f8 = rb * S::features + warp_n * S::warp_feat;
                            store_row8(*reinterpret_cast<const float4*>(tile + lc * S::epi_stride + r4), r4, cl < columns, a.dm8 + r8 * a.ld + f8,
                                       a.ds8 + (r8 * a.ld + f8) / fp8r::kGroup);
                            continue;
                        }
                        if (cl >= columns) continue;
                        const int64_t row = row0 + first + cl;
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

// one map over a byte tensor of rows `row_bytes` apart; box: `box_bytes` of `box_rows` rows
void encode_bytes(MapBytes& m, const uint8_t* base, uint64_t row_bytes, int64_t rows, int box_bytes, int box_rows, bool l2_128) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) throw std::runtime_error("prefill fp4: cuTensorMapEncodeTiled is unavailable");
    if (((uintptr_t) base & 15u) != 0 || rows <= 0) throw std::runtime_error("prefill fp4: a second-term tensor is empty or not 16-byte aligned");
    const cuuint64_t dim[2] = {row_bytes, (cuuint64_t) rows}, str[1] = {row_bytes};
    const cuuint32_t box[2] = {(cuuint32_t) box_bytes, (cuuint32_t) box_rows}, es[2] = {1, 1};
    CUtensorMap t{};
    const CUresult enc = f(&t, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(base), dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                           CU_TENSOR_MAP_SWIZZLE_NONE, l2_128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (enc != CUDA_SUCCESS) throw std::runtime_error("prefill fp4: cuTensorMapEncodeTiled (second term) failed (CUresult " + std::to_string((int) enc) + ")");
    std::memcpy(&m, &t, sizeof m);
}

// A product with fields: w as in launch(), f[b] the fields' tensor of branch b (nullptr: none), slot the experts' slots, n_slot their number
template <bool GATE, int TM>
void launch_rest(const Args& a, const uint8_t* const (&w)[2], const uint8_t* const (&f)[2], const int32_t* slot, int n_slot, int64_t total_rows, cudaStream_t s) {
    using S = RestShape<GATE>;
    static_assert(S::smem <= 99 * 1024, "a block's shared memory on compute capability 12.0");
    Maps maps{}, rmaps{};
    RestArgs ra{slot, 0};
    for (int b = 0; b < S::branches; ++b) {
        encode(maps.w[b], w[b], a.k, (int64_t) a.erows[b] * a.n, S::features, GATE);
        if (f[b] == nullptr) continue;
        encode_bytes(rmaps.w[b], f[b], (uint64_t) a.k / 64 * rs::kBlockBytes, (int64_t) a.rows * n_slot, kRestBytes, S::features, GATE);
        ra.have |= 1 << b;
    }
    static std::atomic<int> sms[64];
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck(cudaErrorInvalidDevice, "device range");
    if (sms[dev].load(std::memory_order_acquire) == 0) {
        ck(cudaFuncSetAttribute(kernel_rest<GATE, TM>, cudaFuncAttributeMaxDynamicSharedMemorySize, S::smem), "smem");
        int c = 0;
        ck(cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev), "sm count");
        sms[dev].store(c, std::memory_order_release);
    }
    const int64_t tasks = max_blocks(total_rows, a.n) * (a.rows / S::features);
    const unsigned grid = (unsigned) std::min<int64_t>(tasks, sms[dev].load(std::memory_order_acquire));
    kernel_rest<GATE, TM><<<grid, S::threads, S::smem, s>>>(maps, rmaps, a, ra);
    ck(cudaGetLastError(), "tma expert gemm, two weight terms");
}

}  // namespace tma
}  // namespace
}  // namespace basalt::prefill::fp4
// ===== END Apache-2.0 section =====
