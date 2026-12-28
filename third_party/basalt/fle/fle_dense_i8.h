// fle_dense_i8.h - FLE code (MIT like the rest of FLE): the dense projections as int8 rows with one FP32 scale a row (Basalt's dense_i8 section), derived at load.
//
// FLE_BASALT_DENSE_I8 = 0 (default): off, nothing allocated.  1: the prompt chain and the decode windows run the int8 rows.  2: only the prompt chain; decode keeps FLE's own tensors.
// LOSSY: Basalt measured KLD +0.0035 +- 0.0004 for int8 rows against Q8_0 blocks in every dense projection (docs/precision/qwen4-35b-a3b.md), one scale for 2048 values in place of
// 64, and in the prompt chain also one activation scale a token.  FLE_BASALT_DENSE_I8_TEILE (mask, default 7) takes only a part: 1 GDN (qkv, z, out), 2 QSA (q, k, v, out),
// 4 shared expert (gate, up, down).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace fle_basalt {

int dense_i8_mode();    ///< FLE_BASALT_DENSE_I8 (0, 1, 2)
int dense_i8_parts();   ///< FLE_BASALT_DENSE_I8_TEILE
/// Bytes of the int8 rows of a [n_out][n_in] matrix: codes, then n_out FP32 scales (kNativeI8Row's layout), rounded up to 256.
size_t dense_i8_bytes(int64_t n_out, int64_t n_in);
bool dense_i8_source(int ggml_type);   ///< Q8_0, BF16, F16
/// Whether build() may take this tensor as BF16: mode 1 with every part, a tensor of the target's layers (the int8 rows replace it there; the draft layer blk.40 keeps its tensors).
bool dense_i8_takes_bf16(const std::string& name);
/// Rows of `src` (device, ggml_type as above, [n_out][n_in]) as int8 rows into dst (dense_i8_bytes, 16-byte aligned): s = amax / 127 over the row, q = rint(x / s), Basalt's
/// rounding (i8_rows.cuh).  Synchronous stream order on `stream` (null: the default stream).
void dense_i8_rows(int ggml_type, const void* src, int64_t n_out, int64_t n_in, void* dst, void* stream);

}  // namespace fle_basalt
