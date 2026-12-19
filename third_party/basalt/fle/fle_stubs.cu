// fle_stubs.cu - FLE: stand-ins for Basalt functions whose sources are not part of FLE's build.
//
//  * dense_sk / dense_sk_supported (Basalt's dense_sk.cu, int8-row packages, adapted from NInfer, Apache-2.0): dense_tc.cu
//    asks dense_sk_supported() and takes its own path when it says false.  GGUF Q8_0 weights never qualify anyway.
//  * exl3_* (Basalt's exl3_kernels.cu, ExLlamaV3 format): iq_kernels.cu names them for EXL3 experts; a GGUF model has none.
// A stub that must not run stops the process with a message instead of computing something wrong.
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"

#include <cstdio>
#include <cstdlib>

namespace basalt::kernels {

bool dense_sk_supported(int, int, int, int, const void*, const void*, const void*) noexcept { return false; }

void dense_sk(const void*, float*, int, const void*, float*, int, const void*, int, int, void*) {
    std::fprintf(stderr, "libfle-basalt: dense_sk is not built (int8-row weights are not supported)\n");
    std::abort();
}

NativeExpertLayout exl3_expert_layout(int, int, int64_t, int64_t) {
    std::fprintf(stderr, "libfle-basalt: EXL3 experts are not built\n");
    std::abort();
}
size_t exl3_expert_scratch_bytes(int64_t, int64_t, int64_t) {
    std::fprintf(stderr, "libfle-basalt: EXL3 experts are not built\n");
    std::abort();
}
void exl3_copy_rows(const float*, float*, int64_t, void*) {
    std::fprintf(stderr, "libfle-basalt: EXL3 experts are not built\n");
    std::abort();
}
void exl3_expert_grouped(const NativeExpertLayout&, const unsigned long long*, const int32_t*, const int32_t*, const int32_t*,
                         const int32_t*, int64_t, int64_t, const float*, void*, float*, void*, int64_t) {
    std::fprintf(stderr, "libfle-basalt: EXL3 experts are not built\n");
    std::abort();
}

}  // namespace basalt::kernels
