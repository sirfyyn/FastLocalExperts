// fle_prompt_fp4.cuh - FLE code (MIT like the rest of FLE): the prompt chain's routed experts in NVFP4 (GGML_TYPE_NVFP4 in FLE's stacked tensors) on
// the 4-bit block-scaled tensor cores (src/prefill/moe_fp4.cu, Basalt's TMA expert batch).  Included once by fle_prompt.cu, inside its anonymous
// namespace (it uses Prompt, Carve, pmark, moe_d16 and the shape constants).
//
// moe_fused (router, route, shared expert) hands over here where the K-quant kernels would start: the layer's input rows to FP4 once per token, the
// (token, k) pairs grouped by expert on the card (fused::group, no host sync), gate/up with the SwiGLU into BF16 H rows, H to FP4, down into BF16
// rows, which the next hc read combines (D16).  The order of the steps is Basalt's Experts::fp4_fused (src/models/qwen4exp/prefill/expert_fp4.cpp @
// cad2bacd, MIT, Copyright (c) 2026 Jesús Gulfo), with one launch over all 256 experts instead of batches of 128 blobs.
//
//   FLE_BASALT_PROMPT_FP4      1 (default) the FP4 tensor cores; 2: the same chain with NVFP4 x int8 products through MMQ (host grouping, slower: the
//                              reference for the new kernels); 0: such a model's prompts stay on FLE's own graph (ggml's NVFP4 kernels)
//   FLE_BASALT_PROMPT_FP4_ACT  activation bits of the FP4 kernels: 4 (default) one FP4 term; 8: two FP4 terms, the second rounds what the first leaves
//                              (about 8 bits, twice the products); 84: 8 bits into gate/up, 4 into down; 48: the other way round
//   FLE_BASALT_PROMPT_FP4_REST_ACT  1 (default): 8 bits for the roles of a layer whose experts carry second weight terms, whatever ACT says; 0: as ACT says

constexpr int kNvfp4Type = 40;   // GGML_TYPE_NVFP4
#include "fle_prompt_kq.cuh"      // Q4_K / Q5_K experts on the same tensor cores (FLE_BASALT_PROMPT_KQ_FP4)

int nvfp4_mode() {
    static const int v = std::getenv("FLE_BASALT_PROMPT_FP4") != nullptr ? std::atoi(std::getenv("FLE_BASALT_PROMPT_FP4")) : 1;
    return v;
}
struct Nvfp4Act {
    bool x2 = false, h2 = false;   // two FP4 terms for the layer's input (gate/up) and for H (down)
};
Nvfp4Act nvfp4_act() {
    static const int v = std::getenv("FLE_BASALT_PROMPT_FP4_ACT") != nullptr ? std::atoi(std::getenv("FLE_BASALT_PROMPT_FP4_ACT")) : 4;
    return {v == 8 || v == 84, v == 8 || v == 48};
}
// A layer's activations: a role whose experts carry second weight terms (FLE_BASALT_NVFP4_REST) gets two FP4 terms even where the setting says one, else
// the activations' rounding hides what the second weight term repairs.  Relative error of the products on real experts and recorded inputs, against
// BF16 (computed on the CPU, layers 3 / 20 / 35): down 14.5-15.2 % with one weight term, 8.9-9.3 % with two and 4-bit H, 2.5-2.6 % with two and 8-bit H;
// gate 10.8-11.6 / 6.6-7.3 / 1.8-2.0 %.
Nvfp4Act nvfp4_act(const Layer& L) {
    static const bool raise = std::getenv("FLE_BASALT_PROMPT_FP4_REST_ACT") == nullptr || std::atoi(std::getenv("FLE_BASALT_PROMPT_FP4_REST_ACT")) != 0;
    Nvfp4Act a = nvfp4_act();
    a.x2 = a.x2 || (raise && L.experts.rest.gate_up());
    a.h2 = a.h2 || (raise && L.experts.rest.down());
    return a;
}
bool nvfp4_layer(const Layer& L) {
    const Experts& E = L.experts;
    return E.gu_type == kNvfp4Type || E.up_type == kNvfp4Type || E.d_type == kNvfp4Type;
}
// the tensors of a layer as the FP4 kernels take them
PF::fp4::Stacked nvfp4_stacked(const Experts& E) {
    PF::fp4::Stacked b;
    b.n = NE;
    b.gate = E.gate;
    b.up = E.up;
    b.down = E.down;
    b.g_stride = (size_t) E.g_stride;
    b.u_stride = (size_t) E.u_stride;
    b.d_stride = (size_t) E.d_stride;
    b.scale = E.nv_scale;
    b.n_embd = N;
    b.ff = FF;
    b.rest = E.rest;   // second weight terms (FLE_BASALT_NVFP4_REST)
    return b;
}
// why the chain does not take a layer with NVFP4 experts (nullptr: it does, or the layer has none)
const char* nvfp4_refuse(const Layer& L) {
    if (!nvfp4_layer(L)) return nullptr;
    const Experts& E = L.experts;
    if (E.gu_type != kNvfp4Type || E.up_type != kNvfp4Type || E.d_type != kNvfp4Type) return "NVFP4 mixed with another type in one expert";
    if (E.stage) return "NVFP4 experts have to be resident on the card (no MoE cache, no streaming)";
    if (!E.nvfp4 || E.nv_scale == nullptr) return "NVFP4 experts without their table of matrix scales";
    if (nvfp4_mode() == 0) return "FLE_BASALT_PROMPT_FP4=0: NVFP4 experts read their prompts on FLE's own graph";
    const char* why = nullptr;
    if (nvfp4_mode() != 2 && !PF::fp4::stacked_fits(nvfp4_stacked(E), &why)) return why;
    return nullptr;
}
bool nvfp4_fp4_ok(const Layer& L) { return kq_fp4_ok(L) || (nvfp4_layer(L) && nvfp4_mode() != 2 && nvfp4_refuse(L) == nullptr); }

// moe_half_on_card's buffers and moe_nvfp4's (0: no layer takes the FP4 kernels)
size_t moe_nvfp4_region(const Prompt& P, int64_t T) {
    int n = 0, nx = 0, nh = 0;
    Nvfp4Act act;   // the widest any layer needs
    for (int il = 0; il < NL; ++il) {
        if (!P.fp4[il] || kq_layer(P.W->layers[(size_t) il])) continue;   // (K-quant layers: moe_kq_region)
        const Nvfp4Act a = nvfp4_act(P.W->layers[(size_t) il]);
        act.x2 = act.x2 || a.x2;
        act.h2 = act.h2 || a.h2;
        ++n;
        nx += a.x2 ? 1 : 0;
        nh += a.h2 ? 1 : 0;
    }
    if (n == 0) return 0;
    const int64_t R = T * KT;
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "fle-basalt prompt: NVFP4 experts of %d layers on the FP4 tensor cores, 8-bit activations into gate/up in %d of them, into down in %d, else 4 bit (FLE_BASALT_PROMPT_FP4_ACT)\n", n, nx, nh);
    }
    return a256((size_t) T * NE * 4) + 2 * a256((size_t) R * 4) + a256((size_t) T * 4) + 2 * a256((size_t) T * SFF * 2) + a256((size_t) T * N * 2) +   // moe_half_on_card
           a256(PF::fp4::token_bytes(T, act.x2 ? 2 * N : N)) + a256((size_t) T * 4) + a256(PF::fused::group_bytes(R, NE)) + 2 * a256((size_t) R * 4) +
           a256((size_t) 3 * (NE + 1) * 4) + a256((size_t) R * FF * 2) + a256(PF::fp4::a4_bytes(R, act.h2 ? 2 * FF : FF, NE)) +
           a256(PF::fp4::scale_count(R, NE) * 4) + a256((size_t) R * N * (moe_d16() ? 2 : 4));   // (E4M3 rows and their scales, FLE_BASALT_PROMPT_D8, take less)
}

// the routed experts of one layer: ids / w / sg / shared as moe_fused has them (router, route and shared expert are done); cv: the region behind
// moe_half_on_card's buffers
void moe_nvfp4(Prompt& P, const Layer& L, int64_t T, Carve cv, const int32_t* ids, const float* w, const float* sg, const uint16_t* shared) {
    if (kq_layer(L)) {   // FLE_BASALT_PROMPT_KQ_FP4
        moe_kq(P, L, T, cv, ids, w, sg, shared);
        return;
    }
    namespace FU = PF::fused;
    namespace F4 = PF::fp4;
    cudaStream_t cs = P.cs;
    const int64_t R = T * KT;
    const Nvfp4Act act = nvfp4_act(L);
    const bool d16 = moe_d16();
    void* a4x = cv.take<uint8_t>(F4::token_bytes(T, act.x2 ? 2 * N : N));
    float* gsx = cv.take<float>((size_t) T);
    void* gscr = cv.take<uint8_t>(FU::group_bytes(R, NE));
    int32_t* slot = cv.take<int32_t>((size_t) R);
    int32_t* srcr = cv.take<int32_t>((size_t) R);
    int32_t* plan = cv.take<int32_t>((size_t) 3 * (NE + 1));
    uint16_t* H = cv.take<uint16_t>((size_t) R * FF);
    void* a4h = cv.take<uint8_t>(F4::a4_bytes(R, act.h2 ? 2 * FF : FF, NE));
    float* gsh = cv.take<float>(F4::scale_count(R, NE));
    void* Dm = cv.take<uint8_t>((size_t) R * N * (d16 ? 2 : 4));
    pmark(P, "moe fp4 quant+group");
    // the half's mixed rows as FP16 (hc_half always writes them): 11 bits are ample for 4 or 8, and half the bytes of the FP32 rows
    F4::quantize_tokens_f16(P.mixed_h, T, N, N, a4x, gsx, cs, act.x2);
    FU::group(ids, R, KT, NE, gscr, slot, srcr, cs);
    const int32_t* off = reinterpret_cast<const int32_t*>(gscr) + NE;   // moe_fused.cu's Tables: cnt[E], then off[E + 1]
    F4::Stacked b = nvfp4_stacked(L.experts);
    b.bounds = off;
    b.tile_off = plan;
    b.blk_off = plan + (NE + 1);
    b.blk_gate = plan + 2 * (NE + 1);
    F4::plan_blocks(off, NE, plan, plan + (NE + 1), cs, plan + 2 * (NE + 1));
    b.ids = srcr;
    b.a4x = a4x;
    b.gsx = gsx;
    b.tokens = T;
    b.total_rows = R;
    b.two_x = act.x2;
    b.two_h = act.h2;
    b.h_bf16 = H;
    b.a4h = a4h;
    b.gsh = gsh;
    const bool d8 = moe_d8() && F4::stacked_down8(b);
    uint8_t* const s8 = (uint8_t*) Dm + (size_t) R * N;   // the scale bytes behind the codes
    if (d8) { b.dm8 = (uint8_t*) Dm; b.ds8 = s8; }
    else if (d16) b.dm16 = (uint16_t*) Dm;
    else b.dm = (float*) Dm;
    pmark(P, "moe fp4 experts");
    // measurement only (FLE_BASALT_PROMPT_WEG bit 1 = 2, as on the MMQ path): the expert products left out (wrong outputs)
    static const bool weg = std::getenv("FLE_BASALT_PROMPT_WEG") != nullptr && (std::atoi(std::getenv("FLE_BASALT_PROMPT_WEG")) & 2) != 0;
    if (!weg) F4::run_stacked(b, cs);
    pmark(P, "moe combine");
    if (d8) P.comb = PF::HcCombine{nullptr, slot, w, shared, sg, (int) KT, (const uint8_t*) Dm, s8};
    else if (d16) P.comb = PF::HcCombine{(const uint16_t*) Dm, slot, w, shared, sg, (int) KT};
    else PF::moe_combine((const float*) Dm, slot, w, shared, sg, P.bo, T, KT, cs);
}
