// FLE code (MIT like the rest of FLE).
// moe_fp4_kq.hpp - the prompt path's Q4_K / Q5_K experts on the FP4 tensor cores (FLE_BASALT_PROMPT_KQ_FP4): the kernels read ggml's blocks in place, split every
// 32 values into two E2M1 terms with UE4M3 scales while a tile is multiplied, and need no other copy of the weights.  See src/prefill/moe_fp4_tma_kq.cuh.
#pragma once

#include "basalt/prefill/moe_fp4.hpp"

#include <cstddef>

namespace basalt::prefill::fp4 {

constexpr int kKqQ4 = 12, kKqQ5 = 13;   ///< GGML_TYPE_Q4_K, GGML_TYPE_Q5_K

/// What one unit of the UE4M3 scales stands for: 448 x 6 units are the largest weight the split holds (5.25), and the second term keeps full precision for
/// sub-blocks whose largest weight is above about 0.002.  The 32 GB file's sub-blocks have largest weights of 0.02 to 1 (sampled on the CPU).
constexpr float kKqUnit = 1.0f / 512.0f;

inline size_t kq_row_bytes(int type, int cols) { return (size_t) cols / 256 * (type == kKqQ5 ? 176 : 144); }

/// A layer's experts as Stacked has them (its `scale` and `rest` are not read; two_x and two_h must be set), the rows in K-quants
struct StackedKq : Stacked {
    int gu_type = -1, d_type = -1;   ///< ggml types of gate and up, of down
    int products = 3;                ///< 3: the split's first term x both activation terms, its second x the first; 4: also second x second.  1: timing only (wrong rows)
};
/// Whether run_kq takes these tensors; `why` (optional): a constant text, nullptr when it does
bool kq_fits(const StackedKq& b, const char** why = nullptr);
/// Throws std::runtime_error
void run_kq(const StackedKq& b, void* stream);

}  // namespace basalt::prefill::fp4
