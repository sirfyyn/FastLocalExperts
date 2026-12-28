// fle_stubs.cu - FLE: stand-ins for Basalt functions whose sources are not part of FLE's build.
//
//  * exl3_* (Basalt's exl3_kernels.cu, ExLlamaV3 format): iq_kernels.cu names them for EXL3 experts; a GGUF model has none.
// A stub that must not run stops the process with a message instead of computing something wrong.
#include "basalt/kernels/exl3_kernels.hpp"

#include <cstdio>
#include <cstdlib>

namespace basalt::kernels {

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
