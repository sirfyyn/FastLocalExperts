// FLE code after Basalt src/kernels/cuda/expert_tma.cuh @ 3f19e3dc1 (MIT, Copyright (c) 2026 Jesús Gulfo; Apache-2.0 parts, see THIRD_PARTY_LICENSES: ninfer):
// the pipelined decode tiles for layers whose NVFP4 experts carry a second term (basalt/kernels/fle_fp4_rest.hpp).  Layers without one keep
// expert_tma.cuh's kernels; nothing there changes.
// ===== BEGIN Apache-2.0 section (NInfer NVFP4 TMA expert kernel via Basalt; licenses/LICENSE-Apache-2.0) =====
#pragma once
// src/kernels/cuda/expert_tma_rest.cuh - what a second term costs here: its bytes (16 beside each 36) and a few integer instructions, no second product.
// A stage carries the item's fields behind its header; a consumer thread joins a base code word and its fields to E2M3 codes (fle_fp4_rest.hpp) and
// converts those to f16 with cvt.rn.f16x2.e2m3x2, one instruction a pair as the E2M1 codes take.  E2M3 has 4 significant bits, the UE4M3 scale 4, so
// the product is exact in f16 and the MMAs, their order and the matrix scale are expert_tma.cuh's.  An expert without a slot (or a role without a
// tensor) reads the word kNeutral instead: its values, and so its output bits, are the base path's, and its fields are never fetched.
//
// The walk over the items.  Direct (windows of at most 8 rows, so no expert has more entries than a tile): a tile is a group, the blocks walk the exact
// count of items and no header stage is needed, as in Basalt's pull request #4057 (MIT).  Otherwise expert_tma.cuh's walk with a header and an end mark.

#include "basalt/kernels/fle_fp4_rest.hpp"
#include "kernels/cuda/expert_tma.cuh"

namespace basalt::kernels::xt {

/// expert_tma.cuh's shape with the fields of the stage's rows behind the item header
template<int K, int CW_, int TT_, int NS_, bool F32_ = false, int KS_ = 256, int PW_ = 1>
struct RestCfg : TmaCfg<K, CW_, TT_, NS_, F32_, KS_, PW_> {
    using Base = TmaCfg<K, CW_, TT_, NS_, F32_, KS_, PW_>;
    static constexpr int RR = KS_ / 64 * rest::kBlockBytes;      ///< bytes of a row's fields in a stage
    static constexpr int RROW = K / 64 * rest::kBlockBytes;      ///< ... in the tensor
    static constexpr int REST_AT = Base::SLOT;                   ///< where they start in a stage
    static constexpr int SLOT = Base::SLOT + Base::ROWS * RR;
    static constexpr int SMEM = NS_ * SLOT + 2 * NS_ * 8;
    static constexpr int MIN_BLOCKS_REST = SMEM <= 49 * 1024 ? 2 : 1;   ///< blocks an SM the registers must leave room for
    static_assert(RR % 16 == 0 && SLOT % 16 == 0, "16-byte copies");
    static_assert(SMEM <= 99 * 1024, "stages fit an SM's shared memory");
};

/// the four bytes of a word as two f16 pairs of E2M3 codes (6 bits a byte), exactly
__device__ __forceinline__ void e2m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.rn.f16x2.e2m3x2 %0, h0; cvt.rn.f16x2.e2m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi) : "r"(w));
}

/// decode_row<kNvfp4> of base and second term: a thread's 8 f16 pairs of one block (w: the sub-block's field word)
__device__ __forceinline__ void decode_row_rest(const uint8_t* blk, uint32_t w, int c, uint32_t (&p)[8]) {
    const uint32_t s2 = ue4m3_f16x2(blk[c]);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(blk + 4 + 8 * c);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(blk + 8 + 8 * c);
    uint32_t lo, hi, d[8];
    rest::e2m3_bytes(u0, rest::fields0(w), lo, hi);
    e2m3x4_f16x2(__byte_perm(lo, hi, 0x5140), d[0], d[1]);
    e2m3x4_f16x2(__byte_perm(lo, hi, 0x7362), d[2], d[3]);
    rest::e2m3_bytes(u1, rest::fields1(w), lo, hi);
    e2m3x4_f16x2(__byte_perm(lo, hi, 0x5140), d[4], d[5]);
    e2m3x4_f16x2(__byte_perm(lo, hi, 0x7362), d[6], d[7]);
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] = hmul2_u(d[j], s2);
}

/// The expert id of a group: its gate rows are at g_base + e * g_stride (a layer's gate tensor is smaller than 4 GiB, as in nvfp4_expert_scales)
__device__ __forceinline__ int nvfp4_expert_id(const void* blob, const NativeExpertLayout& L) {
    return (int) ((uint32_t) ((uint64_t) reinterpret_cast<uintptr_t>(blob) - L.g_base) / (uint32_t) L.g_stride);
}

namespace tma {

/// An expert's slot and which roles of its item have fields: bit 0 the gate rows or the down rows, bit 1 the up rows
template<bool GU>
__device__ __forceinline__ int rest_flags(const rest::Rest& R, const void* blob, const NativeExpertLayout& L, int& slot) {
    slot = R.slot[(GU ? 0 : rest::kSlotDown) + nvfp4_expert_id(blob, L)];
    if (slot < 0) return 0;
    if (GU) return (R.data[0] != nullptr ? 1 : 0) | (R.data[1] != nullptr ? 2 : 0);
    return R.data[2] != nullptr ? 1 : 0;
}

/// consume() of expert_tma.cuh with the second term: the same rows, the same MMA chains
template<bool GU, class C, int NB>
__device__ __forceinline__ void consume_rest(uint8_t* smem, uint64_t* full, uint64_t* empty, int& s, uint32_t& ph, int flags,
                                             float (&acc)[NB][4][4]) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const int ra = GU ? 8 * w + g : 16 * w + 2 * g;
    const int rb = GU ? C::ROWS / 2 + 8 * w + g : 16 * w + 2 * g + 1;
    const bool fa = (flags & 1) != 0, fb = GU ? (flags & 2) != 0 : fa;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
        for (int m = 0; m < 4; ++m) acc[nb][m][0] = acc[nb][m][1] = acc[nb][m][2] = acc[nb][m][3] = 0.0f;
#pragma unroll 1
    for (int q = 0; q < C::KC; ++q) {
        bar_wait(full + s, ph);
        const uint8_t* W = smem + s * C::SLOT;
        const uint8_t* A = W + C::W_SLOT;
        const uint32_t* F = reinterpret_cast<const uint32_t*>(W + C::REST_AT);
#pragma unroll
        for (int h = 0; h < C::KS / 64; ++h) {
            const uint32_t wa = fa ? F[ra * (C::RR / 4) + 4 * h + c] : rest::kNeutral;
            const uint32_t wb = fb ? F[rb * (C::RR / 4) + 4 * h + c] : rest::kNeutral;
            uint32_t pa[8], pb[8];
            decode_row_rest(W + ra * C::RS + 36 * h, wa, c, pa);
            decode_row_rest(W + rb * C::RS + 36 * h, wb, c, pb);
            uint4 b[NB][2];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                if constexpr (C::F32) {   // group 4 h + c: word j = (value j, value j + 8), as expert_rows packs it
                    const uint8_t* ar = A + (nb * 8 + g) * C::AST + (4 * h + c) * kTmaGroupF32;
                    const float4 v0 = *reinterpret_cast<const float4*>(ar), v1 = *reinterpret_cast<const float4*>(ar + 16);
                    const float4 v2 = *reinterpret_cast<const float4*>(ar + 32), v3 = *reinterpret_cast<const float4*>(ar + 48);
                    const auto pk = [](float lo, float hi) {
                        const __half2 x = __floats2half2_rn(lo, hi);
                        return *reinterpret_cast<const uint32_t*>(&x);
                    };
                    b[nb][0] = make_uint4(pk(v0.x, v2.x), pk(v0.y, v2.y), pk(v0.z, v2.z), pk(v0.w, v2.w));
                    b[nb][1] = make_uint4(pk(v1.x, v3.x), pk(v1.y, v3.y), pk(v1.z, v3.z), pk(v1.w, v3.w));
                } else {
                    const uint8_t* ar = A + (nb * 8 + g) * C::AST + 128 * h + 32 * c;
                    b[nb][0] = *reinterpret_cast<const uint4*>(ar);
                    b[nb][1] = *reinterpret_cast<const uint4*>(ar + 16);
                }
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t a[4] = {pa[2 * m], pb[2 * m], pa[2 * m + 1], pb[2 * m + 1]};
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const uint4& bb = b[nb][m >> 1];
                    if (m & 1) mma16816<false>(acc[nb][m], a, bb.z, bb.w);
                    else mma16816<false>(acc[nb][m], a, bb.x, bb.y);
                }
            }
        }
        fence_reads();
        __syncwarp();
        if (lane == 0) bar_arrive(empty + s);
        if (++s == C::NS) { s = 0; ph ^= 1u; }
    }
}

/// The stages of one item (group gi, entries [e0, e0 + n), row block rblk): produce_item()'s copies in expert_tma.cuh, then the fields of the roles that
/// have them
template<bool GU, class C, bool Direct, class F>
__device__ __forceinline__ void fill_item_rest(uint8_t* smem, uint64_t* full, uint64_t* empty, const Plan& P, const NativeExpertLayout& L,
                                               const rest::Rest& R, const void* __restrict__ X, int gi, int e0, int n, int rblk, int& s, uint32_t& ph,
                                               F&& before_act) {
    const int lane = threadIdx.x & 31, pw = (int) (threadIdx.x >> 5) - C::CW;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    int slot;
    const int flags = rest_flags<GU>(R, blob, L, slot);
    const size_t role_bytes = (size_t) (GU ? L.n_ff : L.n_embd) * C::RROW;   // an expert's fields of one role
    const uint8_t* fa = (flags & 1) ? R.data[GU ? 0 : 2] + (size_t) slot * role_bytes : nullptr;
    const uint8_t* fb = (flags & 2) ? R.data[1] + (size_t) slot * role_bytes : nullptr;
    const auto rowbase = [&](int r) -> const uint8_t* {
        if (GU) {
            const bool up = r >= C::ROWS / 2;
            const int i = rblk * C::ROWS / 2 + (up ? r - C::ROWS / 2 : r);
            return blob + (up ? L.up_off : 0) + (size_t) i * C::ROWB;
        }
        return blob + L.down_off + (size_t) (rblk * C::ROWS + r) * C::ROWB;
    };
    const auto arow_of = [&](int t) { return GU ? P.tok[e0 + t] : e0 + t; };
    for (int q = 0; q < C::KC; ++q) {
        bar_wait(empty + s, ph ^ 1u);
        uint8_t* W = smem + s * C::SLOT;
        uint8_t* A = W + C::W_SLOT;
        uint8_t* Fs = W + C::REST_AT;
        if constexpr (C::KC == 1 && C::PW == 1 && !C::F32) {   // whole rows: bulk copies
            static_assert(((C::ROWS * C::RS) & 15) == 0 && (!GU || (((C::ROWS / 2) * C::RS) & 15) == 0), "16-byte bulk copy");
            if (pw == 0 && lane == 0) {
                if constexpr (!Direct) {
                    int* hd = reinterpret_cast<int*>(A + C::A_SLOT);
                    hd[0] = gi; hd[1] = e0; hd[2] = n;
                }
                const uint64_t pol = evict_first_policy();
                if constexpr (GU) {
                    constexpr uint32_t half_b = (C::ROWS / 2) * C::RS, half_f = (C::ROWS / 2) * C::RR;
                    const size_t row_off = (size_t) (rblk * C::ROWS / 2) * C::ROWB, f_off = (size_t) (rblk * C::ROWS / 2) * C::RROW;
                    bar_expect_tx(full + s, 2 * half_b + (fa ? half_f : 0u) + (fb ? half_f : 0u));
                    bulk_g2s(W, blob + row_off, half_b, full + s, pol);
                    bulk_g2s(W + half_b, blob + L.up_off + row_off, half_b, full + s, pol);
                    if (fa) bulk_g2s(Fs, fa + f_off, half_f, full + s, pol);
                    if (fb) bulk_g2s(Fs + half_f, fb + f_off, half_f, full + s, pol);
                } else {
                    constexpr uint32_t tot_b = C::ROWS * C::RS, tot_f = C::ROWS * C::RR;
                    bar_expect_tx(full + s, tot_b + (fa ? tot_f : 0u));
                    bulk_g2s(W, blob + L.down_off + (size_t) (rblk * C::ROWS) * C::ROWB, tot_b, full + s, pol);
                    if (fa) bulk_g2s(Fs, fa + (size_t) (rblk * C::ROWS) * C::RROW, tot_f, full + s, pol);
                }
                bar_arrive(full + s);
            }
        } else {
            if constexpr (!Direct) {
                if (pw == 0 && lane == 0) {   // the header, released by its own arrival
                    int* hd = reinterpret_cast<int*>(A + C::A_SLOT);
                    hd[0] = gi; hd[1] = e0; hd[2] = n;
                    bar_arrive(full + s);
                }
            }
            const uint64_t pol = evict_first_policy();
            constexpr int WP = C::RS / 16, WN = C::ROWS * WP;
#pragma unroll 4
            for (int id = lane + 32 * pw; id < WN; id += 32 * C::PW) {
                const int r = id / WP, pc = id - r * WP;
                cp_async16_ef(W + r * C::RS + 16 * pc, rowbase(r) + q * C::RS + 16 * pc, pol);
            }
            if (flags != 0) {   // the fields: one 16-byte piece per 64 values of a row
                constexpr int FP = C::RR / 16, FN = C::ROWS * FP, H = C::ROWS / 2;
#pragma unroll 4
                for (int id = lane + 32 * pw; id < FN; id += 32 * C::PW) {
                    const int r = id / FP, pc = id - r * FP;
                    const bool up = GU && r >= H;
                    const uint8_t* base = up ? fb : fa;
                    if (base == nullptr) continue;
                    const int i = GU ? rblk * H + (up ? r - H : r) : rblk * C::ROWS + r;
                    cp_async16_ef(Fs + r * C::RR + 16 * pc, base + (size_t) i * C::RROW + q * C::RR + 16 * pc, pol);
                }
            }
        }
        if (q == 0) before_act(gi);
        // the activations: 32 16-byte pieces an entry (64 FP32: piece p of group p / 4 at its 16 p % 4 bytes)
        if constexpr (GU && C::F32) {
            const float* XF = static_cast<const float*>(X);
            constexpr int FPC = C::KS / 4;
            for (int id = lane + 32 * pw; id < n * FPC; id += 32 * C::PW) {
                const int t = id / FPC, pc = id % FPC;
                cp_async16(A + t * C::AST + (pc >> 2) * kTmaGroupF32 + 16 * (pc & 3),
                           XF + (size_t) arow_of(t) * (C::KC * C::KS) + q * C::KS + 4 * pc);
            }
        } else {
            constexpr int APC = C::KS / 8;
            for (int id = lane + 32 * pw; id < n * APC; id += 32 * C::PW) {
                const int t = id / APC, pc = id % APC;
                cp_async16(A + t * C::AST + 16 * pc, static_cast<const uint16_t*>(X) + (size_t) arow_of(t) * (C::KC * C::KS) +
                                                         q * C::KS + 8 * pc);
            }
        }
        cp_arrive(full + s);
        if (++s == C::NS) { s = 0; ph ^= 1u; }
    }
}

/// The producer warps: every item of this block, stage after stage; without Direct then the end mark.  `pre`: the first item's first weights and fields
/// are issued before the wait for the previous kernel (constant data).
template<bool GU, class C, bool PDL, bool Direct>
__device__ __forceinline__ void produce_rest(uint8_t* smem, uint64_t* full, uint64_t* empty, const Plan& P, const NativeExpertLayout& L,
                                             const rest::Rest& R, const void* __restrict__ X, int nblk, bool pre) {
    int s = 0;
    uint32_t ph = 0;
    bool waited = !pre;
    const auto on_first_act = [&](int) {
        if (!waited) {   // the first activations come from the previous kernel
            if constexpr (PDL) pdl_wait();
            waited = true;
        }
    };
    if constexpr (Direct) {
        const int items = *P.n_groups * nblk;
        for (int item = blockIdx.x; item < items; item += gridDim.x) {
            const int gi = item / nblk, e0 = P.start[gi];
            fill_item_rest<GU, C, true>(smem, full, empty, P, L, R, X, gi, e0, P.start[gi + 1] - e0, item - gi * nblk, s, ph, on_first_act);
        }
    } else {
        __shared__ int t3s[C::PW][3];
        const int lane = threadIdx.x & 31, pw = (int) (threadIdx.x >> 5) - C::CW;
        int* const t3 = t3s[pw];
        for (int item = blockIdx.x;; item += gridDim.x) {
            find_tile<C::TT>(P, item / nblk, t3);
            __syncwarp();
            const int gi = t3[0], e0 = t3[1], n = t3[2];
            __syncwarp();
            if (gi < 0) {   // past the call's tiles: the end mark, a header of group -1 for the consumers
                bar_wait(empty + s, ph ^ 1u);
                if (pw == 0 && lane == 0) {
                    *reinterpret_cast<int*>(smem + s * C::SLOT + C::W_SLOT + C::A_SLOT) = -1;
                    bar_arrive(full + s);
                }
                cp_arrive(full + s);
                break;
            }
            fill_item_rest<GU, C, false>(smem, full, empty, P, L, R, X, gi, e0, n, item % nblk, s, ph, on_first_act);
        }
    }
    if (!waited) { if constexpr (PDL) pdl_wait(); }
}

/// The consumer warps' side of one item from stage s: the products and the stores of consume_item() in expert_tma.cuh
template<bool GU, class C>
__device__ __forceinline__ void consume_group_rest(uint8_t* smem, uint64_t* full, uint64_t* empty, const Plan& P, const NativeExpertLayout& L,
                                                   const rest::Rest& R, int gi, int e0, int n, int rblk, int& s, uint32_t& ph,
                                                   uint16_t* __restrict__ H, float* __restrict__ out) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    int slot;
    const int flags = rest_flags<GU>(R, blob, L, slot);
    const float s0 = expert_scale<kNvfp4>(blob, L, GU ? 0 : 2), s1 = GU ? expert_scale<kNvfp4>(blob, L, 1) : 0.0f;
    const int pos = GU ? xh_pos(rblk * C::ROWS / 2 + 8 * w + g) : rblk * C::ROWS + 16 * w + 2 * g;
    const auto run = [&](auto nbc) {
        constexpr int NB = decltype(nbc)::value;
        float acc[NB][4][4];
        consume_rest<GU, C, NB>(smem, full, empty, s, ph, flags, acc);
#pragma unroll
        for (int nb = 0; nb < NB; ++nb)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int t = nb * 8 + 2 * c + p;
                if (t >= n) continue;
                if constexpr (GU) {
                    const float hv = swiglu(L, __fmul_rn(chains(acc[nb], p), s0), __fmul_rn(chains(acc[nb], 2 + p), s1));
                    H[(size_t) (e0 + t) * L.n_ff + pos] = __half_as_ushort(__float2half_rn(hv));
                } else {
                    const float2 v = make_float2(__fmul_rn(chains(acc[nb], p), s0), __fmul_rn(chains(acc[nb], 2 + p), s0));
                    *reinterpret_cast<float2*>(out + (size_t) P.dst[e0 + t] * L.n_embd + pos) = v;
                }
            }
    };
    switch ((n + 7) >> 3) {   // the n8 blocks as a template constant, as in expert_tma.cuh
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: if constexpr (C::TT >= 16) run(std::integral_constant<int, 2>{}); break;
        case 3: if constexpr (C::TT >= 24) run(std::integral_constant<int, 3>{}); break;
        default: if constexpr (C::TT >= 32) run(std::integral_constant<int, 4>{}); break;
    }
}

/// The consumer warps: every item of this block
template<bool GU, class C, bool Direct>
__device__ __forceinline__ void consume_all_rest(uint8_t* smem, uint64_t* full, uint64_t* empty, const Plan& P, const NativeExpertLayout& L,
                                                 const rest::Rest& R, int nblk, uint16_t* __restrict__ H, float* __restrict__ out) {
    int s = 0;
    uint32_t ph = 0;
    if constexpr (Direct) {
        const int items = *P.n_groups * nblk;
        for (int item = blockIdx.x; item < items; item += gridDim.x) {
            const int gi = item / nblk, e0 = P.start[gi];
            consume_group_rest<GU, C>(smem, full, empty, P, L, R, gi, e0, P.start[gi + 1] - e0, item - gi * nblk, s, ph, H, out);
        }
    } else {
        for (int item = blockIdx.x;; item += gridDim.x) {
            bar_wait(full + s, ph);   // the header of the item's first stage
            const int* hd = reinterpret_cast<const int*>(smem + s * C::SLOT + C::W_SLOT + C::A_SLOT);
            const int gi = hd[0], e0 = hd[1], n = hd[2];
            if (gi < 0) break;   // the end mark
            consume_group_rest<GU, C>(smem, full, empty, P, L, R, gi, e0, n, item % nblk, s, ph, H, out);
        }
    }
}

template<class C, bool Direct>
__device__ __forceinline__ void init_bars_rest(uint64_t* full, uint64_t* empty) {
    if (threadIdx.x != 0) return;
    constexpr bool bulk = C::KC == 1 && C::PW == 1 && !C::F32;   // the bulk copies' own arrival carries the header, if any
    for (int s = 0; s < C::NS; ++s) {
        bar_init(full + s, 32 * C::PW + (!Direct || bulk ? 1 : 0));
        bar_init(empty + s, C::CW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

}  // namespace tma

/// gate_up_tma with the second terms of gate and up (each only where it exists)
template<int K, class C, bool PDL, bool Direct>
__global__ void __launch_bounds__(C::NT, C::MIN_BLOCKS_REST) gate_up_tma_rest(Plan P, NativeExpertLayout L, rest::Rest R, const void* __restrict__ X,
                                                             uint16_t* __restrict__ H) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + C::NS * C::SLOT);
    uint64_t* empty = full + C::NS;
    const int nblk = 2 * (int) L.n_ff / C::ROWS;
    tma::init_bars_rest<C, Direct>(full, empty);
    if constexpr (PDL) { pdl_wait(); pdl_launch_dependents(); }   // the plan
    __syncthreads();
    if ((int) (threadIdx.x >> 5) >= C::CW) {
        tma::produce_rest<true, C, PDL, Direct>(smem, full, empty, P, L, R, X, nblk, false);
        return;
    }
    tma::consume_all_rest<true, C, Direct>(smem, full, empty, P, L, R, nblk, H, nullptr);
#else
    (void) P; (void) L; (void) R; (void) X; (void) H;
    __trap();
#endif
}

/// down_tma with the down matrix's second term
template<int K, class C, bool PDL, bool Direct>
__global__ void __launch_bounds__(C::NT, C::MIN_BLOCKS_REST) down_tma_rest(Plan P, NativeExpertLayout L, rest::Rest R, const uint16_t* __restrict__ H,
                                                          float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(128) uint8_t smem[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem + C::NS * C::SLOT);
    uint64_t* empty = full + C::NS;
    const int nblk = (int) L.n_embd / C::ROWS;
    tma::init_bars_rest<C, Direct>(full, empty);   // the plan came before gate/up
    __syncthreads();
    if ((int) (threadIdx.x >> 5) >= C::CW) {
        tma::produce_rest<false, C, PDL, Direct>(smem, full, empty, P, L, R, H, nblk, true);
        if constexpr (PDL) pdl_launch_dependents();
        return;
    }
    if constexpr (PDL) { pdl_wait(); pdl_launch_dependents(); }   // before any write
    tma::consume_all_rest<false, C, Direct>(smem, full, empty, P, L, R, nblk, nullptr, out);
#else
    (void) P; (void) L; (void) R; (void) H; (void) out;
    __trap();
#endif
}

}  // namespace basalt::kernels::xt
// ===== END Apache-2.0 section =====
