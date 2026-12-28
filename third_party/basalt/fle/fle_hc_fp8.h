// fle_hc_fp8.h - FLE code (MIT like the rest of FLE): the hyper-connection matrices as E4M3 rows (Basalt's hc_fp8 section), derived at load from FLE's F16 / BF16 tensors.
//
// FLE_BASALT_HC_FP8=1 (default 0): the decode windows' reads run Basalt's FP8 mix chain (hc_fp8_mix.cu) and the prompt chain its FP8 path (as FLE_BASALT_PROMPT_HC8=1) on ONE set of
// copies, so the state a prompt leaves and the windows after it are computed on the same rounding.  LOSSY: Basalt gives about KLD +0.002 for E4M3 rows against the int8 blocks FLE uses
// otherwise (docs/precision/qwen4-35b-a3b.md).  The MTP draft layer keeps its int8 copies.
#pragma once

#include <cstddef>
#include <cstdint>

namespace fle_basalt {

/// One half's copies: down [256][8192] and up [8192][256] as E4M3 codes with one BF16 scale a row
struct HcF8 {
    uint8_t *dq = nullptr, *uq = nullptr;
    uint16_t *ds = nullptr, *us = nullptr;
};
bool hc_fp8_on();   ///< FLE_BASALT_HC_FP8=1

}  // namespace fle_basalt
