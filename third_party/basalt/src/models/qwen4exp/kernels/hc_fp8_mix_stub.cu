// hc_fp8_mix_stub.cu - FLE: stand-in for Basalt's hc_fp8_mix.cu (an FP8 hyper-connection read built on code adapted from
// NInfer, Apache-2.0, which is not part of FLE's build).  No FP8 copies exist, so the 2048-wide read always takes
// Basalt's own 8-bit-copy kernel (hc_fused_read_a3b).
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

namespace basalt::kernels {

void hc_fp8_mix_register(const void*, const std::uint8_t*, const std::uint16_t*) {}
bool hc_fp8_mix_has(const void*) { return false; }
bool hc_fp8_mix_read(const HcFusedArgs&, void*) { return false; }

}  // namespace basalt::kernels
