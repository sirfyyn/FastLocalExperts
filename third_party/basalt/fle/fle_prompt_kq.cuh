// fle_prompt_kq.cuh - FLE code (MIT like the rest of FLE): the prompt chain's routed experts in Q4_K / Q5_K on the 4-bit block-scaled tensor cores
// (basalt/prefill/moe_fp4_kq.hpp, src/prefill/moe_fp4_tma_kq.cuh).  Included once by fle_prompt_fp4.cuh, inside fle_prompt.cu's anonymous namespace.
//
// The kernels read ggml's blocks where they are, FLE's stacked tensors on the card or a slot of the ring, and round every 32 values to two E2M1 terms while they
// multiply: no second copy of an expert, no other file.  The steps are moe_nvfp4's (fle_prompt_fp4.cuh) with two activation terms everywhere.
//
//   FLE_BASALT_PROMPT_KQ_FP4   0 (default) Basalt's fused int8 kernels (moe_fused); 1: the FP4 tensor cores, three products (term 1 x both activation terms, term 2
//                              x the first); 2: all four.  LOSSY against 0: two terms leave 0.9 % of a weight, two activation terms about 1 % of an activation.
//                              Layers with other expert types keep moe_fused.

int kq_mode() {
    static const int v = std::getenv("FLE_BASALT_PROMPT_KQ_FP4") != nullptr ? std::max(0, std::min(2, std::atoi(std::getenv("FLE_BASALT_PROMPT_KQ_FP4")))) : 0;
    return v;
}
bool kq_layer(const Layer& L) {
    const auto known = [](int t) { return t == PF::fp4::kKqQ4 || t == PF::fp4::kKqQ5; };
    const Experts& E = L.experts;
    return known(E.gu_type) && E.up_type == E.gu_type && known(E.d_type);
}
PF::fp4::StackedKq kq_stacked(const Experts& E) {
    PF::fp4::StackedKq b;
    b.n = NE;
    b.gate = E.gate;
    b.up = E.up;
    b.down = E.down;
    b.g_stride = (size_t) E.g_stride;
    b.u_stride = (size_t) E.u_stride;
    b.d_stride = (size_t) E.d_stride;
    b.gu_type = E.gu_type;
    b.d_type = E.d_type;
    b.n_embd = N;
    b.ff = FF;
    b.two_x = b.two_h = true;
    b.products = kq_mode() == 2 ? 4 : 3;
    return b;
}
// The switch is on and the kernels take the layer.  Experts in host memory (E.stage) are read from a ring slot, whose base is 256-byte aligned: only the strides decide.
bool kq_fp4_ok(const Layer& L) {
    if (kq_mode() == 0 || !kq_layer(L)) return false;
    PF::fp4::StackedKq b = kq_stacked(L.experts);
    if (L.experts.stage) {
        b.gate = reinterpret_cast<const uint8_t*>((uintptr_t) 256);
        b.up = b.gate + b.g_stride * NE;
        b.down = b.up + b.u_stride * NE;
    }
    const char* why = nullptr;
    const bool ok = PF::fp4::kq_fits(b, &why);
    static bool said = false;
    if (!ok && !said) {
        said = true;
        std::fprintf(stderr, "fle-basalt prompt: FLE_BASALT_PROMPT_KQ_FP4: layer %d keeps the int8 kernels: %s\n", L.il, why);
    }
    return ok;
}

// moe_half_on_card's buffers and moe_kq's (0: no layer takes these kernels)
size_t moe_kq_region(const Prompt& P, int64_t T) {
    int n = 0;
    for (int il = 0; il < NL; ++il) n += P.fp4[il] && kq_layer(P.W->layers[(size_t) il]) ? 1 : 0;
    if (n == 0) return 0;
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "fle-basalt prompt: Q4_K / Q5_K experts of %d layers on the FP4 tensor cores, split into two terms, %d products (FLE_BASALT_PROMPT_KQ_FP4=%d)\n", n,
                     kq_mode() == 2 ? 4 : 3, kq_mode());
    }
    const int64_t R = T * KT;
    return a256((size_t) T * NE * 4) + 2 * a256((size_t) R * 4) + a256((size_t) T * 4) + 2 * a256((size_t) T * SFF * 2) + a256((size_t) T * N * 2) +   // moe_half_on_card
           a256(PF::fp4::token_bytes(T, 2 * N)) + a256((size_t) T * 4) + a256(PF::fused::group_bytes(R, NE)) + 2 * a256((size_t) R * 4) + a256((size_t) 3 * (NE + 1) * 4) +
           a256((size_t) R * FF * 2) + a256(PF::fp4::a4_bytes(R, 2 * FF, NE)) + a256(PF::fp4::scale_count(R, NE) * 4) + a256((size_t) R * N * (moe_d16() ? 2 : 4));
}

// the routed experts of one layer, called by moe_nvfp4 with its arguments
void moe_kq(Prompt& P, const Layer& L, int64_t T, Carve cv, const int32_t* ids, const float* w, const float* sg, const uint16_t* shared) {
    namespace FU = PF::fused;
    namespace F4 = PF::fp4;
    cudaStream_t cs = P.cs;
    const int64_t R = T * KT;
    const bool d16 = moe_d16();
    void* a4x = cv.take<uint8_t>(F4::token_bytes(T, 2 * N));
    float* gsx = cv.take<float>((size_t) T);
    void* gscr = cv.take<uint8_t>(FU::group_bytes(R, NE));
    int32_t* slot = cv.take<int32_t>((size_t) R);
    int32_t* srcr = cv.take<int32_t>((size_t) R);
    int32_t* plan = cv.take<int32_t>((size_t) 3 * (NE + 1));
    uint16_t* H = cv.take<uint16_t>((size_t) R * FF);
    void* a4h = cv.take<uint8_t>(F4::a4_bytes(R, 2 * FF, NE));
    float* gsh = cv.take<float>(F4::scale_count(R, NE));
    void* Dm = cv.take<uint8_t>((size_t) R * N * (d16 ? 2 : 4));
    pmark(P, "moe kq quant+group");
    F4::quantize_tokens_f16(P.mixed_h, T, N, N, a4x, gsx, cs, true);
    FU::group(ids, R, KT, NE, gscr, slot, srcr, cs);
    const int32_t* off = reinterpret_cast<const int32_t*>(gscr) + NE;   // moe_fused.cu's Tables: cnt[E], then off[E + 1]
    F4::StackedKq b = kq_stacked(L.experts);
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
    b.h_bf16 = H;
    b.a4h = a4h;
    b.gsh = gsh;
    if (d16) b.dm16 = (uint16_t*) Dm;
    else b.dm = (float*) Dm;
    pmark(P, "moe kq experts");
    // measurement only (FLE_BASALT_PROMPT_WEG bit 1 = 2, as on the other expert paths): the expert products left out (wrong outputs)
    static const bool weg = std::getenv("FLE_BASALT_PROMPT_WEG") != nullptr && (std::atoi(std::getenv("FLE_BASALT_PROMPT_WEG")) & 2) != 0;
    if (!weg) F4::run_kq(b, cs);
    pmark(P, "moe combine");
    if (d16) P.comb = PF::HcCombine{(const uint16_t*) Dm, slot, w, shared, sg, (int) KT};
    else PF::moe_combine((const float*) Dm, slot, w, shared, sg, P.bo, T, KT, cs);
}
