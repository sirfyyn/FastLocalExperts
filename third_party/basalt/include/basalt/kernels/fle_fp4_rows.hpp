// include/basalt/kernels/fle_fp4_rows.hpp - FLE code (MIT like the rest of FLE): the row form of an NVFP4 dense matrix for the decode windows (FLE_BASALT_DENSE_FP4).
//
// A matrix [n_out][n_in], n_in a multiple of 256: rows of n_in / 256 super-blocks of 144 bytes, one after the other, and one FP32 scale for the whole matrix, kept outside.
//   bytes 0..15              UE4M3 scale of the 16-value groups 0..15 (exponent in bits 3..6, mantissa in bits 0..2, bit 7 clear)
//   bytes 16 + 16 j + v      j = 0..7, v = 0..15: low nibble the E2M1 code of value 32 j + v (group 2 j), high nibble that of value 32 j + 16 + v (group 2 j + 1)
//   E2M1 code                bit 3 the sign, bits 0..2 the magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6
//   value                    code x scale of its group x scale of the matrix
// The numbers are those of ggml's NVFP4 blocks (36 bytes: four scales, then 8 bytes a group with value v low and v + 8 high); only the order differs: a lane's eight codes for the two
// products of a 32-value block lie in one word, so one table lookup serves both (the word order of IQ4_XS).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

constexpr int kFleFp4Row = 1040;      ///< this form as a projection type, beside kNativeI8Row (1001); no ggml type
constexpr int kFp4RowSb = 144;        ///< bytes of 256 values

inline constexpr size_t fp4_row_bytes(int64_t n_in) { return (size_t) (n_in / 256) * kFp4RowSb; }
inline constexpr size_t fp4_rows_bytes(int64_t n_out, int64_t n_in) { return (size_t) n_out * fp4_row_bytes(n_in); }

}  // namespace basalt::kernels
