// include/basalt/models/qwen4exp/kernels/fle_fp4_dense.hpp - FLE code (MIT like the rest of FLE): one dense projection given as NVFP4 rows (fle_fp4_rows.hpp) for a decode window.
#pragma once

namespace basalt::kernels {

/// 1 to 8 rows, n_in 2048 or 4096, n_out a multiple of 16, w 16-byte aligned.
bool fp4_dense_supported(int n_in, int n_out, int T, const void* w);
/// y [T][n_out] = the rows of w (times scale) against the q8_1 rows xq [T][n_in / 32 * 36].  Started through launch_pdl; a row's bits do not depend on T.
void fp4_dense(const void* w, float scale, const void* xq, float* y, int n_in, int n_out, int T, void* stream);

}  // namespace basalt::kernels
