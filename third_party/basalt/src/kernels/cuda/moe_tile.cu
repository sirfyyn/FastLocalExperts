// Adapted from Basalt src/kernels/cuda/moe_tile.cu @ 3f19e3dc1 (main, 25 Dec 2026; with pull request #4066) (MIT, Copyright (c) 2026 Jesús Gulfo).
// FLE changes (fp4 variant): the layout comes from the caller (FLE's stacked tensors and scale table) instead of a blob table; the MXFP8 kernels,
// the tensor-parallel width 256, the shapes above 1024 pairs (FLE's windows have at most 64) and the peer tier's launches are left out; the choice
// for few SMs is a parameter (TileForm) instead of asking for an integrated GPU; pdl_will_launch / pdl_consume_plain of Basalt's newer pdl.hpp are
// local here (FLE's pdl.hpp is older); persistent_grid takes the two kernels as arguments; an error throws instead of ending the process.
// src/kernels/cuda/moe_tile.cu - a decode window's routed experts on tensor cores (moe_ffn.hpp): expert_tile.cuh's
// products over the plan's groups, FP32 accumulation. NVFP4 runs on the pipelined kernels of kernels/cuda/expert_tma.cuh
// with f16 activation rows at xh_pos. An entry's bits do not depend on the tile shape or the pairs beside it
// (expert_tile.cuh), so the shapes below serve every window.
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/fle_schalter.hpp"
#include "kernels/cuda/expert_tma.cuh"
#include "kernels/cuda/expert_tma_rest.cuh"   // FLE: layers whose experts carry a second weight term

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>

namespace basalt::kernels::moe {
namespace {

namespace xt = basalt::kernels::xt;

constexpr int kHidden = 2048, kFf = 512;   // the widths the kernels are built for
constexpr int kMaxTileDevs = 64;
constexpr int kMaxTilePairs = 1024;        // FLE: the wider shapes of upstream are not built

void check_err(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));   // FLE: caught by the window, FLE's graph goes on
}

void check(const char* what) { check_err(cudaGetLastError(), what); }

// Basalt's pdl.hpp (newer than FLE's copy): whether the next launch_pdl of `func` will carry the attribute, and a plain launch's share of the
// scope's plain allowance
bool tile_pdl_will_launch(const void* func) {
#if defined(PDL_LAUNCH)
    PdlState& ps = pdl_state();
    return ps.on && ps.plain == 0 && pdl_kernel_ok(func);
#else
    (void) func;
    return false;
#endif
}
void tile_pdl_consume_plain() {
#if defined(PDL_LAUNCH)
    PdlState& ps = pdl_state();
    if (ps.on && ps.plain > 0) --ps.plain;
#endif
}

// a thread a pair of one 16-value group: values j and j + 8 as one f16 word at the group's word j
template<bool PDL>
__global__ void rows_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    if constexpr (PDL) {
        pdl_wait();
        pdl_launch_dependents();
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    const __half2 h = __floats2half2_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// Gate/up: up to kSmallGateUp pairs stages FP32 rows directly (32 gate + 32 up rows by 8 entries over 4 stages, skipping
// rows_kernel); above that, rows_kernel packs f16 rows first and 32 + 32 rows by 16 entries (KS=512, 2 stages, 4 producer
// warps) read them. kFormCompact: full-K bulk copies (16 + 16 rows by 8 entries, 1 stage) at every size.
using GateUpSmall = xt::TmaCfg<kHidden, 4, 8, 4, true, 256, 4>;
using GateUpSmallBulk = xt::TmaCfg<kHidden, 2, 8, 1, false, kHidden, 1>;
using GateUpMid = xt::TmaCfg<kHidden, 4, 16, 2, false, 512, 4>;
constexpr int kSmallGateUp = 8;

// Down: full-K weight slices via persistent bulk CTA copies with evict-first L2 hint over 2 stages, scaling from 64 rows by
// 8 entries (up to kSmallDown pairs, keeping wide SM counts filled) to 128 rows by 8 entries. kFormCompact: 32 rows by 8.
using DownBulk = xt::TmaCfg<kFf, 2, 8, 2, false, kFf, 1>;
using DownBulk64 = xt::TmaCfg<kFf, 4, 8, 2, false, kFf, 1>;
using DownBulk128 = xt::TmaCfg<kFf, 8, 8, 2, false, kFf, 1>;
constexpr int kSmallDown = 16;

// FLE: the shapes with a second weight term.  Gate/up as above; the widest down shape (128 rows, two whole-row stages) would need 120 KB with the
// fields, so it streams half rows over three stages with two producer warps.  A call uses them only when its layer has fields for the role.
using GateUpSmallRest = xt::RestCfg<kHidden, 4, 8, 4, true, 256, 4>;
using GateUpSmallBulkRest = xt::RestCfg<kHidden, 2, 8, 1, false, kHidden, 1>;
using GateUpMidRest = xt::RestCfg<kHidden, 4, 16, 2, false, 512, 4>;
using DownBulkRest = xt::RestCfg<kFf, 2, 8, 2, false, kFf, 1>;
using DownBulk64Rest = xt::RestCfg<kFf, 4, 8, 2, false, kFf, 1>;
using Down128Rest = xt::RestCfg<kFf, 8, 8, 3, false, 256, 2>;

xt::Plan plan_of(const TilePlan& p) {
    xt::Plan x;
    x.ptr = p.ptr;
    x.start = p.start;
    x.n_groups = p.n_groups;
    x.dst = p.dst;
    x.tok = p.tok;
    return x;
}

// Launches a kernel in the mode matching the PDL launch state: only the PDL instantiation emits griddepcontrol.wait /
// launch_dependents, while the plain instantiation avoids wait overhead when PDL is off.
template<typename KT, typename KF, typename... Args>
void launch_kernel_mode(bool pdl, KT kt, KF kf, dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
    if (pdl)
        launch_pdl(kt, grid, block, smem, s, args...);
    else {
        tile_pdl_consume_plain();   // the plain launch takes one plain allowance, as launch_pdl's plain branch does
        kf<<<grid, block, smem, s>>>(args...);
    }
}

void launch_rows_f16(const float* x, int rows, uint16_t* xh, cudaStream_t s) {
    const int words = rows * kHidden / 2;
    if (words <= 0) return;
    const bool pdl = tile_pdl_will_launch((const void*) rows_kernel<true>);
    launch_kernel_mode(pdl, rows_kernel<true>, rows_kernel<false>, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words,
                       reinterpret_cast<uint32_t*>(xh));
}

// Persistent kernel shared-memory attribute and occupancy cache, per (tile shape, kernel pair, device); Part: 0 gate/up, 1 down.
template<class C, int Part, bool Direct>
int persistent_grid(const void* kt, const void* kf, int items, bool pdl) {
    static std::mutex mu;
    static std::atomic<bool> ready[kMaxTileDevs] = {};
    static int res_pdl[kMaxTileDevs] = {};
    static int res_plain[kMaxTileDevs] = {};
    int dev = 0;
    check_err(cudaGetDevice(&dev), "moe tile device");
    int resident = 0;
    if (dev >= 0 && dev < kMaxTileDevs && ready[dev].load(std::memory_order_acquire)) {
        resident = pdl ? res_pdl[dev] : res_plain[dev];
    } else {
        std::lock_guard<std::mutex> lock(mu);
        if (dev >= 0 && dev < kMaxTileDevs && ready[dev].load(std::memory_order_relaxed)) {
            resident = pdl ? res_pdl[dev] : res_plain[dev];
        } else {
            if (C::SMEM > 44 * 1024) {
                check_err(cudaFuncSetAttribute(kt, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::SMEM), "moe tile smem");
                check_err(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::SMEM), "moe tile smem");
            }
            int sms = 0, per_t = 0, per_f = 0;
            check_err(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "moe tile sms");
            check_err(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_t, kt, C::NT, C::SMEM), "moe tile occ");
            check_err(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_f, kf, C::NT, C::SMEM), "moe tile occ");
            const int rt = sms * (per_t > 0 ? per_t : 1);
            const int rf = sms * (per_f > 0 ? per_f : 1);
            if (dev >= 0 && dev < kMaxTileDevs) {
                res_pdl[dev] = rt;
                res_plain[dev] = rf;
                ready[dev].store(true, std::memory_order_release);
            }
            resident = pdl ? rt : rf;
        }
    }
    return items < resident ? items : resident;
}

// Basalt pull request #4057 (open on 25 December 2026): when no group of the plan has more entries than a tile, a tile is a group and the kernels walk
// an exact count of items without a header stage.  FLE's window plans (resident_plan, native_router_pair_plan_2048) split at kGroupMaxEntries = 8
// entries and every tile shape here takes at least 8.  FLE_BASALT_NVFP4_DIREKT=0: the walk with headers, as before.  An entry's bits are the same.
constexpr int kPlanGroupMax = 8;
int plan_group_max() {
    static const int n = fle_schalter("FLE_BASALT_NVFP4_DIREKT", 1) != 0 ? kPlanGroupMax : 0;
    return n;
}

template<class C, bool Direct>
void gate_up_dispatch(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    auto* kt = xt::gate_up_tma<kHidden, C, true, Direct>;
    auto* kf = xt::gate_up_tma<kHidden, C, false, Direct>;
    const int items = xt::max_tiles_bounded(p.pairs, e.n_expert, C::TT, Direct ? kPlanGroupMax : 0) * (2 * kFf / C::ROWS);
    const bool pdl = tile_pdl_will_launch((const void*) kt);
    const int grid = persistent_grid<C, 0, Direct>((const void*) kt, (const void*) kf, items, pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), *e.layout, xh, h);
}

template<class C>
void gate_up_one(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    static_assert(C::TT >= kPlanGroupMax, "a group fits a tile");
    if (plan_group_max() > 0) gate_up_dispatch<C, true>(e, p, xh, h, s);
    else gate_up_dispatch<C, false>(e, p, xh, h, s);
}

template<class C, bool Direct>
void down_dispatch(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kt = xt::down_tma<kFf, C, true, Direct>;
    auto* kf = xt::down_tma<kFf, C, false, Direct>;
    const int items = xt::max_tiles_bounded(p.pairs, e.n_expert, C::TT, Direct ? kPlanGroupMax : 0) * (kHidden / C::ROWS);
    const bool pdl = tile_pdl_will_launch((const void*) kt);
    const int grid = persistent_grid<C, 1, Direct>((const void*) kt, (const void*) kf, items, pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), *e.layout, h, y);
}

template<class C>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    static_assert(C::TT >= kPlanGroupMax, "a group fits a tile");
    if (plan_group_max() > 0) down_dispatch<C, true>(e, p, h, y, s);
    else down_dispatch<C, false>(e, p, h, y, s);
}

// FLE: persistent_grid of either form: <C>, or <C, Part, Direct> once Basalt pull request #4057's direct plans are in (Part 0 gate/up, 1 down)
template<class C, int Part>
int rest_grid(const void* kt, const void* kf, int items, bool pdl) {
    if constexpr (requires { persistent_grid<C, Part, false>(kt, kf, items, pdl); }) return persistent_grid<C, Part, false>(kt, kf, items, pdl);
    else return persistent_grid<C>(kt, kf, items, pdl);
}
// FLE: gate_up_one and down_one with the second weight terms.  A window of at most 8 rows has at most 8 entries an expert (one a row), as many as the
// smallest tile holds: the kernels then walk the plan's groups directly, without header stages (Direct)
constexpr int kDirectPairs = 64;
template<class C, bool Direct> struct RestPair : C {};   // the grid cache is per shape: with and without Direct are two kernel pairs
template<class C, bool Direct>
void gate_up_rest_run(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    auto* kt = xt::gate_up_tma_rest<kHidden, C, true, Direct>;
    auto* kf = xt::gate_up_tma_rest<kHidden, C, false, Direct>;
    const int items = (Direct ? std::min(p.pairs, e.n_expert) : xt::max_tiles(p.pairs, e.n_expert, C::TT)) * (2 * kFf / C::ROWS);
    const bool pdl = tile_pdl_will_launch((const void*) kt);
    const int grid = rest_grid<RestPair<C, Direct>, 0>((const void*) kt, (const void*) kf, items, pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), *e.layout, *e.rest, xh, h);
}
template<class C>
void gate_up_rest_one(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    if (p.pairs <= kDirectPairs) gate_up_rest_run<C, true>(e, p, xh, h, s);
    else gate_up_rest_run<C, false>(e, p, xh, h, s);
}
template<class C, bool Direct>
void down_rest_run(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kt = xt::down_tma_rest<kFf, C, true, Direct>;
    auto* kf = xt::down_tma_rest<kFf, C, false, Direct>;
    const int items = (Direct ? std::min(p.pairs, e.n_expert) : xt::max_tiles(p.pairs, e.n_expert, C::TT)) * (kHidden / C::ROWS);
    const bool pdl = tile_pdl_will_launch((const void*) kt);
    const int grid = rest_grid<RestPair<C, Direct>, 1>((const void*) kt, (const void*) kf, items, pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), *e.layout, *e.rest, h, y);
}
template<class C>
void down_rest_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    if (p.pairs <= kDirectPairs) down_rest_run<C, true>(e, p, h, y, s);
    else down_rest_run<C, false>(e, p, h, y, s);
}

void check_shape(const Experts& e, const TilePlan& p, const char* what) {
    const bool ok = e.layout != nullptr && e.type == xt::kNvfp4 && e.layout->gu_type == xt::kNvfp4 && e.layout->up_type == xt::kNvfp4 &&
                    e.layout->d_type == xt::kNvfp4 && e.layout->d_delta == 0 && e.layout->n_embd == kHidden && e.layout->n_ff == kFf;
    if (!ok || e.hidden != kHidden || e.ff != kFf || e.n_expert <= 0 || e.n_expert > xt::kMaxGroups || p.pairs > kMaxTilePairs) {
        char b[256];
        std::snprintf(b, sizeof(b), "%s: type %d, hidden %d, width %d, %d experts, %d pairs%s (built for NVFP4 %d x %d, %d experts, %d pairs)", what, e.type,
                      e.hidden, e.ff, e.n_expert, p.pairs, ok ? "" : ", layout not NVFP4 or not stacked with equal strides", kHidden, kFf, xt::kMaxGroups,
                      kMaxTilePairs);
        throw std::runtime_error(b);
    }
}

}  // namespace

void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream, int form) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe gate_up_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if (e.rest != nullptr && e.rest->gate_up()) {   // FLE: two weight terms
        const bool stream_rows = form == kFormStream || (form != kFormCompact && p.pairs <= kSmallGateUp);
        if (!stream_rows) launch_rows_f16(x, rows, xh, s);
        if (stream_rows) gate_up_rest_one<GateUpSmallRest>(e, p, x, h, s);
        else if (form == kFormCompact) gate_up_rest_one<GateUpSmallBulkRest>(e, p, xh, h, s);
        else gate_up_rest_one<GateUpMidRest>(e, p, xh, h, s);
    } else if (form == kFormCompact) {
        launch_rows_f16(x, rows, xh, s);
        gate_up_one<GateUpSmallBulk>(e, p, xh, h, s);
    } else if (form == kFormStream || p.pairs <= kSmallGateUp) {
        gate_up_one<GateUpSmall>(e, p, x, h, s);
    } else {
        launch_rows_f16(x, rows, xh, s);
        gate_up_one<GateUpMid>(e, p, xh, h, s);
    }
    check("moe gate_up_tile");
}

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream, int form) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if (e.rest != nullptr && e.rest->down()) {   // FLE: two weight terms (form 2: the 64-row shape at every size, to compare the two)
        if (form == kFormCompact) down_rest_one<DownBulkRest>(e, p, h, y, s);
        else if (form == kFormStream || p.pairs <= kSmallDown) down_rest_one<DownBulk64Rest>(e, p, h, y, s);
        else down_rest_one<Down128Rest>(e, p, h, y, s);
    } else if (form == kFormCompact) down_one<DownBulk>(e, p, h, y, s);
    else if (p.pairs <= kSmallDown) down_one<DownBulk64>(e, p, h, y, s);
    else down_one<DownBulk128>(e, p, h, y, s);
    check("moe down_tile");
}

}  // namespace basalt::kernels::moe
