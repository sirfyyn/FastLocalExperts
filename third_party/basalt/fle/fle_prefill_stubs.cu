// fle_prefill_stubs.cu - FLE (stage 1a of "prefill in FLE"): what the prompt-path building blocks taken from Basalt v0.10.0
// (cad2bacd) call outside the files FLE took over.
//
//  * ggml_blck_size / ggml_type_size / ggml_type_name: real.  Basalt defines them in src/kernels/cpu/ggml/ggml_quants.c (the
//    CPU quantizers, not taken); MMQ (src/prefill/moe_mmq.cu) needs only the block sizes and names, so they come from a table
//    over ggml_common.h's block types here, the values of llama.cpp's type_traits (MIT, Copyright (c) 2023-2026 The ggml
//    authors).  The symbols are hidden (CUDA_VISIBILITY_PRESET hidden, version script): nothing outside libfle-basalt.so
//    sees them, and they never bind to libggml-base's functions of the same name.
//  * i8::* (Basalt's src/prefill/i8_gemm.cu, the int8 W8A8 prompt GEMM, adapted from NInfer, Apache-2.0): not taken.  Reached
//    only through Gemm::i8_multi / i8 hc rows (int8 copies of dense weights), which Tess's GGUF weights never select.
//  * mxfp8::* (src/prefill/moe_mxfp8.cu, MXFP8 experts on block-scaled FP8 tensor cores): not taken; MMQ reaches it only
//    for GGML_TYPE_MXFP8 experts, which a Tess GGUF has none of.
//  * gdn_prompt_warm (src/kernels/cuda/gdn_prompt.cu, Apache-2.0), qsa_prompt_union_warm (qsa_prompt_union.cu, Apache-2.0),
//    fp4::warm (src/prefill/moe_fp4.cu, Apache-2.0): kernels.cu's warm_kernels() calls them; with nothing to warm they do
//    nothing.
// A stub that must not run stops the process with a message instead of computing something wrong (as fle_stubs.cu).
#define GGML_COMMON_DECL_CUDA
#include "basalt/ggml/ggml_common.h"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

struct TypeRow {
    const char* name;
    int64_t blck;
    size_t size;
};

// llama.cpp's type_traits for the types basalt/ggml/ggml.h names (blck_size, type_size = sizeof(block))
TypeRow type_row(int t) {
    switch (t) {
        case GGML_TYPE_Q2_0:    return {"q2_0", QK2_0, sizeof(block_q2_0)};
        case GGML_TYPE_Q5_0:    return {"q5_0", QK5_0, sizeof(block_q5_0)};
        case GGML_TYPE_Q5_1:    return {"q5_1", QK5_1, sizeof(block_q5_1)};
        case GGML_TYPE_Q8_0:    return {"q8_0", QK8_0, sizeof(block_q8_0)};
        case GGML_TYPE_Q8_1:    return {"q8_1", QK8_1, sizeof(block_q8_1)};
        case GGML_TYPE_Q2_K:    return {"q2_K", QK_K, sizeof(block_q2_K)};
        case GGML_TYPE_Q3_K:    return {"q3_K", QK_K, sizeof(block_q3_K)};
        case GGML_TYPE_Q4_K:    return {"q4_K", QK_K, sizeof(block_q4_K)};
        case GGML_TYPE_Q5_K:    return {"q5_K", QK_K, sizeof(block_q5_K)};
        case GGML_TYPE_Q6_K:    return {"q6_K", QK_K, sizeof(block_q6_K)};
        case GGML_TYPE_Q8_K:    return {"q8_K", QK_K, sizeof(block_q8_K)};
        case GGML_TYPE_IQ2_XXS: return {"iq2_xxs", QK_K, sizeof(block_iq2_xxs)};
        case GGML_TYPE_IQ2_XS:  return {"iq2_xs", QK_K, sizeof(block_iq2_xs)};
        case GGML_TYPE_IQ3_XXS: return {"iq3_xxs", QK_K, sizeof(block_iq3_xxs)};
        case GGML_TYPE_IQ4_NL:  return {"iq4_nl", QK4_NL, sizeof(block_iq4_nl)};
        case GGML_TYPE_IQ3_S:   return {"iq3_s", QK_K, sizeof(block_iq3_s)};
        case GGML_TYPE_IQ2_S:   return {"iq2_s", QK_K, sizeof(block_iq2_s)};
        case GGML_TYPE_IQ4_XS:  return {"iq4_xs", QK_K, sizeof(block_iq4_xs)};
        case GGML_TYPE_IQ1_S:   return {"iq1_s", QK_K, sizeof(block_iq1_s)};
        case GGML_TYPE_IQ1_M:   return {"iq1_m", QK_K, sizeof(block_iq1_m)};
        case GGML_TYPE_MXFP4:   return {"mxfp4", QK_MXFP4, sizeof(block_mxfp4)};
        case GGML_TYPE_NVFP4:   return {"nvfp4", QK_NVFP4, sizeof(block_nvfp4)};
        case GGML_TYPE_MXFP8:   return {"mxfp8", QK_MXFP8, sizeof(block_mxfp8)};
        default:                return {nullptr, 0, 0};
    }
}

[[noreturn]] void not_built(const char* what) {
    std::fprintf(stderr, "libfle-basalt: %s is not built (prompt path, stage 1a)\n", what);
    std::abort();
}

}  // namespace

extern "C" {
int64_t ggml_blck_size(enum ggml_type type) { return type_row((int) type).blck; }
size_t ggml_type_size(enum ggml_type type) { return type_row((int) type).size; }
const char* ggml_type_name(enum ggml_type type) { return type_row((int) type).name; }
}

namespace basalt::kernels {
// gdn_prompt_warm: src/kernels/cuda/gdn_prompt.cu (stage 1b, Apache-2.0, Nr. 1977)
void qsa_prompt_union_warm() {}   // qsa_prompt_union.cu (Apache-2.0) not taken: nothing to warm
}  // namespace basalt::kernels

namespace basalt::prefill::fp4 {
void warm() {}                    // moe_fp4.cu (Apache-2.0) not taken: nothing to warm
}  // namespace basalt::prefill::fp4

namespace basalt::prefill::i8 {
size_t plane_bytes(int64_t, int64_t) { not_built("i8 prompt GEMM (i8_gemm.cu)"); }
float* plane_scales(void*, int64_t, int64_t) { not_built("i8 prompt GEMM (i8_gemm.cu)"); }
void quantize(const void*, In, int64_t, int64_t, int64_t, void*, void*) { not_built("i8 prompt GEMM (i8_gemm.cu)"); }
void gemm_segmented(const Segment*, int, int64_t, const void*, int64_t, Epilogue, void*, void*, size_t) {
    not_built("i8 prompt GEMM (i8_gemm.cu)");
}
}  // namespace basalt::prefill::i8

namespace basalt::prefill::mxfp8 {
void plan_blocks(const int32_t*, int, int32_t*, void*) { not_built("MXFP8 prompt experts (moe_mxfp8.cu)"); }
void quantize_rows(const float*, const int32_t*, int64_t, int64_t, int64_t, void*, void*) {
    not_built("MXFP8 prompt experts (moe_mxfp8.cu)");
}
void swiglu_clamped_quantize(const float*, const float*, int64_t, int64_t, float, void*, void*) {
    not_built("MXFP8 prompt experts (moe_mxfp8.cu)");
}
void run(const Product&, void*) { not_built("MXFP8 prompt experts (moe_mxfp8.cu)"); }
}  // namespace basalt::prefill::mxfp8
