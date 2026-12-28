// Adapted from Basalt src/prefill/moe_fp4.cu @ cad2bacd (v0.10.0) (Apache-2.0 sections: Infernix / ninfer, see THIRD_PARTY_LICENSES;
// the rest MIT, Copyright (c) 2026 Jesús Gulfo).  FLE: the prompt chain's NVFP4 experts over FLE's stacked tensors (run_stacked); the blob forms
// (run, run_group, run_batch) and their non-TMA kernels are not taken.
// ===== BEGIN Apache-2.0 section (Infernix grouped NVFP4 GEMM, ninfer NVFP4 expert TMA kernels, via Basalt) =====
// src/prefill/moe_fp4.cu - see include/basalt/prefill/moe_fp4.hpp.
// The block-scaled MMA wrapper and the tile structure (64-token tiles x 128 weight rows, eight warps, activation
// fragments through ldmatrix, scale registers per 64-wide K step) follow Infernix's grouped NVFP4 GEMM
// (src/ops/offloaded_sparse_moe/cuda/wide_expert.cuh, src/ops/common/mma.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>

// One translation unit on purpose (upstream's reason): a .cu file is one CUDA module, and a module loads as a whole at the first use of any of its
// kernels.  warm() touches one kernel for all of them.

#include "moe_fp4_common.cuh"
#include "moe_fp4_quant.cuh"
#include "moe_fp4_tma.cuh"
#include "moe_fp4_tma_rest.cuh"
#include "moe_fp4_tma_kq.cuh"   // FLE: Q4_K / Q5_K rows (kq_fits, run_kq)

namespace basalt::prefill::fp4 {

bool tma_fits(int n_embd, int ff) { return tma::fits(n_embd, ff); }

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * (size_t) ((cols + kKTile - 1) / kKTile) * kAStage;
}
size_t scale_count(int64_t rows, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * kTileTokens;
}

void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate) {
    if (n <= 0 || n > 1024) throw std::runtime_error("prefill fp4: " + std::to_string(n) + " experts to plan");
    plan_blocks_kernel<<<1, (n + 31) / 32 * 32, 0, (cudaStream_t) stream>>>(bounds, n, tile_off, blk_off, blk_gate, tma::kGateTiles);
    ck(cudaGetLastError(), "plan blocks");
}

// FLE: rows as E4M3 codes (Stacked::dm8) from every down kernel of this layer?  The kernels with a second weight term (moe_fp4_tma_rest.cuh, where the tree has it)
// write them once that file defines FLE_FP4_REST_D8.
bool stacked_down8(const Stacked& s) {
#ifdef FLE_FP4_REST_D8
    (void) s;
    return true;
#else
    return [](const auto& b) {
        if constexpr (requires { b.rest.down(); }) return !b.rest.down();
        else return true;
    }(s);
#endif
}

size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t) (cols / 2 + cols / 16); }

// (FLE: the widths of Qwen4-35B-A3B only)
void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream, bool two) {
    if (tokens <= 0) return;
    const unsigned grid = (unsigned) ((tokens + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (cols != 2048) throw std::runtime_error("prefill fp4: " + std::to_string(cols) + " token columns");
    if (two) quantize_kernel<4, true, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else quantize_kernel<4, true><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    ck(cudaGetLastError(), "quantize tokens");
}
void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream, bool two) {
    if (tokens <= 0) return;
    const unsigned grid = (unsigned) ((tokens + 7) / 8);
    const cudaStream_t s = (cudaStream_t) stream;
    if (cols != 2048) throw std::runtime_error("prefill fp4: " + std::to_string(cols) + " FP16 token columns");
    if (two) quantize_kernel<4, true, true, uint16_t><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    else quantize_kernel<4, true, false, uint16_t><<<grid, 256, 0, s>>>(x, nullptr, nullptr, nullptr, 0, (uint8_t*) a4, gs, (int) cols, ld, tokens);
    ck(cudaGetLastError(), "quantize tokens f16");
}

// FLE: the experts of one layer in one launch a product (run_batch's three steps: gate/up with the SwiGLU into BF16 H, H to FP4, down)
bool stacked_fits(const Stacked& b, const char** why) {
    const char* w = nullptr;
    const size_t gr = (size_t) b.n_embd / 64 * 36, dr = (size_t) b.ff / 64 * 36;
    if (b.n <= 0 || b.n > 1024 || !tma_fits(b.n_embd, b.ff) || b.ff != 512) w = "expert shape";
    else if (b.gate == nullptr || b.up == nullptr || b.down == nullptr || b.scale == nullptr) w = "expert tensors or matrix scales missing";
    else if (((uintptr_t) b.gate | (uintptr_t) b.up | (uintptr_t) b.down | (uintptr_t) b.scale) & 15u) w = "expert tensors not 16-byte aligned";
    else if (b.g_stride < gr * (size_t) b.ff || b.u_stride < gr * (size_t) b.ff || b.d_stride < dr * (size_t) b.n_embd ||
             b.g_stride % gr != 0 || b.u_stride % gr != 0 || b.d_stride % dr != 0) w = "expert strides are not whole NVFP4 rows";
    else if (b.rest.any() && (((uintptr_t) b.rest.data[0] | (uintptr_t) b.rest.data[1] | (uintptr_t) b.rest.data[2]) & 15u || b.n > basalt::kernels::rest::kSlotDown ||
                              (b.rest.gate_up() && b.rest.n_slot[0] <= 0) || (b.rest.down() && b.rest.n_slot[1] <= 0))) w = "second weight terms not aligned or without slots";
    if (why != nullptr) *why = w;
    return w == nullptr;
}

void run_stacked(const Stacked& b, void* stream) {
    if (b.total_rows <= 0) return;
    const char* why = nullptr;
    if (!stacked_fits(b, &why)) throw std::runtime_error(std::string("prefill fp4: ") + why);
    const cudaStream_t s = (cudaStream_t) stream;
    const int kN = b.n_embd, kFF = b.ff;
    const size_t gr = (size_t) kN / 64 * 36, dr = (size_t) kFF / 64 * 36;
    tma::Args a{};
    a.n = b.n; a.bounds = b.bounds; a.tile_off = b.tile_off; a.blk_off = b.blk_off; a.blk_gate = b.blk_gate; a.ids = b.ids;
    a.rows = kFF; a.k = kN;
    a.erows[0] = (int) (b.g_stride / gr); a.erows[1] = (int) (b.u_stride / gr);
    a.scale = b.scale;
    a.a4 = (const uint8_t*) b.a4x;
    a.a4s = (const uint8_t*) b.a4x + (size_t) b.tokens * (size_t) ((b.two_x ? 2 : 1) * kN / 2);
    a.gs = b.gsx; a.h = b.h_bf16; a.ld = kFF;
    const uint8_t* const gu[2] = {b.gate, b.up};
    if (b.rest.gate_up()) {   // FLE: two weight terms
        const uint8_t* const f[2] = {b.rest.data[0], b.rest.data[1]};
        if (b.two_x) tma::launch_rest<true, 2>(a, gu, f, b.rest.slot, b.rest.n_slot[0], b.total_rows, s);
        else tma::launch_rest<true, 1>(a, gu, f, b.rest.slot, b.rest.n_slot[0], b.total_rows, s);
    } else if (b.two_x) tma::launch<true, 2>(a, gu, b.total_rows, s);
    else tma::launch<true, 1>(a, gu, b.total_rows, s);

    const unsigned qblocks = (unsigned) std::min<int64_t>(1024, (b.total_rows + 7) / 8);
    if (b.two_h) quantize_bf16_kernel<512, true><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
    else quantize_bf16_kernel<512><<<qblocks, 256, 0, s>>>(b.h_bf16, b.bounds, b.tile_off, b.n, (uint8_t*) b.a4h, b.gsh);
    ck(cudaGetLastError(), "quantize_bf16");

    a.rows = kN; a.k = kFF;
    a.erows[0] = (int) (b.d_stride / dr); a.erows[1] = 0;
    a.a4 = (const uint8_t*) b.a4h; a.a4s = nullptr; a.gs = b.gsh; a.h = nullptr; a.dm = b.dm; a.dm16 = b.dm16; a.ld = kN;
    a.dm8 = b.dm8; a.ds8 = b.ds8;
    const uint8_t* const dn[2] = {b.down, nullptr};
    if (b.rest.down()) {   // FLE: two weight terms
        const uint8_t* const f[2] = {b.rest.data[2], nullptr};
        const int32_t* const slot = b.rest.slot + basalt::kernels::rest::kSlotDown;
        if (b.two_h) tma::launch_rest<false, 2>(a, dn, f, slot, b.rest.n_slot[1], b.total_rows, s);
        else tma::launch_rest<false, 1>(a, dn, f, slot, b.rest.n_slot[1], b.total_rows, s);
    } else if (b.two_h) tma::launch<false, 2>(a, dn, b.total_rows, s);
    else tma::launch<false, 1>(a, dn, b.total_rows, s);
}

void warm() {
    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, plan_blocks_kernel);
    (void) cudaGetLastError();
}
}  // namespace basalt::prefill::fp4
// ===== END Apache-2.0 section =====
