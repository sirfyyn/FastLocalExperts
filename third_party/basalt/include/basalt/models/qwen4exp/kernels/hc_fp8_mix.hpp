// Adapted from Basalt include/basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp @ 07bf510c (MIT, Copyright (c) 2026 Jesús Gulfo; originated in Strata, MIT)
// FLE changes: comment reworded; kHcFp8StreamColumns as upstream main 3f19e3dc; hc_fp8_mix_inject and hc_fp8_mix_forget are FLE's.
// include/basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp - the hyper-connection read at the 2048-wide shape (hc_lr 256) as
// NInfer's FP8 gated-residual mix chain (src/models/qwen4exp/kernels/hc_fp8_mix.cu); FLE registers copies with FLE_BASALT_HC_FP8=1 only.
//
// The read's operations are hc_fused.hpp's (R' = R + bo * 2 sigmoid(inj / 4), the stream norms, lo = silu(w_down . xn
// / 4), inject = w_inject . xn, mixed = mean_c xn[c] * sigmoid(w_up . lo)) on E4M3 copies of w_down and w_up (one BF16
// scale a row) with E4M3 activations (one scale a token or K segment); w_inject stays BF16.  Writes R_out, mixed and
// inject_out; lo, rs and xn are not written.
#pragma once

#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

#include <cstdint>

namespace basalt::kernels {

/// The widest window the read takes on its stream route, which forms the routed experts' combine (HcFusedArgs::c_parts)
/// once a feature: a window this narrow leaves its combine to the next read.
inline constexpr int kHcFp8StreamColumns = 2;
/// The E4M3 copy of the BF16 matrix `w` (codes [rows][cols], BF16 row scales [rows]), on the current device.
void hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales);
/// FLE: the BF16 rows [4][8192] a read takes for w_inject == key (FLE passes the address of an int8 copy); without an entry w_inject itself is read as BF16.
void hc_fp8_mix_inject(const void* key, const std::uint16_t* rows);
/// FLE: drops what is registered under `w`.
void hc_fp8_mix_forget(const void* w);
/// Whether `w` has a registered copy.
bool hc_fp8_mix_has(const void* w);
/// Enqueue the read (a.T up to 16, upstream 512; a.n_embd 2048) on `stream`; false when w_down or w_up has no copy.
bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream);

}  // namespace basalt::kernels
