// Adapted from Basalt include/basalt/models/qwen4exp/kernels/q80_vhead.hpp @ 3f19e3dc (main, after v0.11.0) (MIT, Copyright (c) 2026 Jesús Gulfo; originated in Strata, MIT)
// include/basalt/models/qwen4exp/kernels/q80_vhead.hpp - a Q8_0 output head (FLE: n_in 2048) held as bit planes and its two-stage verify head.
//
// The planes: a row keeps its bytes (34 per block), laid out as the block scales (fp16), then for every code u = q + 128 its
// bits 2..5 (a nibble plane), its bits 6..7 and its bits 0..1 (two 2-bit planes).  The exact rows read the planes
// back into the Q8_0 codes and run native_mmvq's arithmetic: a logit is the same bits as the Q8_0 head's (FLE: as FLE's native_mmvq adds them, see q80_vhead.cu).
//
// The two-stage head reads the scales and the top six bits of every code.  With the low two bits l in [0, 3] unknown,
// sum q y = 4 sum (u >> 2) y + sum l y - 128 sum y lies within 1.5 sum |y| of its value at l = 1.5, so every row's
// logit is inside [c - w, c + w] (w widened for the float rounding of both sides).  A lower bound of the K-th largest
// c - w is the column's threshold; the rows whose c + w reaches it are scored exactly.  Every row of the exact top K
// is among them, so the K largest entries of the column, their order and their values are the exact head's; every
// other entry holds its upper bound, below all K of them.
//
// FLE leaves out: the share of the head on another card, the exact pass over every row from six columns on, the 2560-wide rows.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

bool q80p_supported(int n_in, int ncols);
/// Rows [0, n) of a Q8_0 head of n_in values a row rewritten as planes, in place.
void q80p_pack(void* rows, int n_in, int64_t n, void* stream);

/// The two-stage head over 1..8 columns.  `k` (device, set before the launch): the exact list's length, 1..64; 0 runs every row exactly.
/// `scratch`: q80p_vhead_scratch_bytes(), zeroed once before first use (each call leaves its histogram and counter zeroed).
size_t q80p_vhead_scratch_bytes();
void q80p_vhead(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, const int* k,
                void* scratch, void* stream);
/// FLE: the columns' thresholds [8] of the last call with k > 0 (device): a column's K largest logits are at or above its threshold, every entry below it is no
/// candidate.  Not written by a call with k = 0.
const float* q80p_vhead_thresholds(const void* scratch);
/// The widest exact list the two-stage head keeps.
constexpr int kQ80pKeepMax = 64;

// ---- FLE's coarse form (FLE_BASALT_VHEAD_BITS=4 or 3): a smaller screen and lists of the exact rows
//
// The screen reads a separate copy that holds only the block scales and the top 4 (or 3) bits of the codes (q80p_coarse.cuh); the exact rows come from the Q8_0 rows themselves.
// The dropped bits l of a code are taken at the middle of their cell.  What that leaves out of a logit, sum d_w d_x sum (l - mean) q_x, is a sum of 2048 bounded, centred terms; with
// l even over its cell and independent of the input its standard deviation is s = sqrt(V sum_b (d_w d_x)^2 sum q_x^2), V = 21.25 for 4 bits and 85.25 for 3, and it exceeds t s on one
// side with probability at most exp(-t^2 / 2) (an even distribution's moment generating function lies below the Gaussian's with its variance).  The margin m of a row is sigma x its s.
//
// A candidate can only be missed when two rows deviate together: K rows i have c_i - m_i at or above the threshold, so if a row r of the exact top K is not listed (c_r + m_r below it),
// one of the K is not in the top K, z_i <= z_r, and (c_i - z_i) + (z_r - c_r) > m_i + m_r.  For rows of the same s that has probability at most exp(-sigma^2) a pair: 1.6e-28 at
// sigma 8 (the default for 4 bits), 5e-22 at sigma 7 (3 bits); over all pairs of any row with a top-32 row 1e-21 and 4e-15 a column.  That is a statistical bound, not the proof of the
// six-bit form, so it is watched: a miss needs a deviation above one margin, and every exactly scored row is compared with its screened value.  Q80pLists::worst holds the largest
// |exact - screened| in margins; above 1 the caller rebuilds the lists from the plain head.  (The rows that are not listed are not seen: the watch tests the model of the noise.)
// Measured on Tess's output.weight with 1,440 recorded final states (3.6e8 row-column pairs, on the CPU): spread 1.02 s, largest deviation 5.9 s at 4 bits and 6.3 s at 3; none of 38,400
// top-32 entries missed even with a margin of 3 s.  The best token deviates most (1.2 to 1.4 s on average: a block's largest value sits at +-127, the edge of its cell).
struct Q80pLists {
    int n[8];      ///< entries of the column's list
    int nan[8];    ///< 1: a listed logit of the column is a NaN
    int worst;     ///< float bits: the largest |exact - screened| of a listed row in units of the margin (above 1: outside)
    int pad[15];
    // [8][n_out] 64-bit keys follow (q80p_list_keys): the exact logits that can be among the column's K largest, in no order
};
static_assert(sizeof(Q80pLists) == 128);

bool q80c_supported(int n_in, int bits);
/// Bytes of the coarse copy of n rows, and of the lists of a head of n_out rows (zeroed once before first use).
size_t q80c_bytes(int n_in, int64_t n, int bits);
size_t q80c_list_bytes(int n_out);
/// The coarse copy of rows [0, n) of the Q8_0 head `rows` (which is only read).
void q80c_pack(const void* rows, void* coarse, int n_in, int64_t n, int bits, void* stream);
/// The two-stage head on the coarse copy: as q80p_vhead (same k, scratch, thresholds; y holds the screened upper bounds and the exact logits of the listed rows; k = 0 scores every
/// row exactly from `rows`), and the exact logits of each column's listed rows as keys in `lists` (not touched by a call with k = 0).
void q80c_vhead(const void* rows, const void* coarse, int bits, float sigma, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, const int* k, void* scratch,
                void* lists, void* stream);

// ---- FLE: the draft layer's shortlist head (FLE_BASALT_MTP_KOPF), one column whose draw carries noise
//
// The draft is the row with the largest score s_r = z_r inv_td + g_r (g_r: the noise of token ids[r], include/fle_wurf.h; without noise s_r = z_r).  The screen gives every row
// c_r with |z_r - c_r| <= m_r but for a chance of exp(-sigma^2 / 2) a side (the margin of the coarse form above).  Rows whose upper score reaches the second largest lower score, or whose
// upper logit comes within 4 of the largest lower logit, are scored exactly from the Q8_0 rows (the plain head's bits); every other row keeps c_r in y.  So the draft, the two best
// scores and the largest logit read from y are the plain head's; sums over all rows (softmax, entropy) see c_r for the rows far behind, off by about m_r / sigma each with either sign.
// A row outside its margin can cost a draft, never a wrong token: the target decides every token.
struct Q80wStand {   ///< counters over all calls (device, at the start of the scratch)
    unsigned long long genau;   ///< rows scored exactly
    unsigned int n;             ///< calls
    int worst;                  ///< float bits: the largest |exact - screened| of a scored row, in margins
};
constexpr int kQ80wMaxRows = 1 << 20;
size_t q80w_scratch_bytes(int n_max);   ///< zeroed once before first use
void q80w_head(const void* rows, const void* coarse, int bits, float sigma, const void* x_q8_1, float* y, const int* ids, int n_in, int n_out, float inv_td, unsigned long long key,
               bool noise, void* scratch, void* stream);

#if defined(__CUDACC__)
__host__ __device__ inline unsigned long long* q80p_list_keys(Q80pLists* l) { return reinterpret_cast<unsigned long long*>(l + 1); }
__host__ __device__ inline const unsigned long long* q80p_list_keys(const Q80pLists* l) { return reinterpret_cast<const unsigned long long*>(l + 1); }
/// A logit's bits and its token id as one key: larger = larger logit, then the smaller id (-0 as +0); never 0.  The order of FLE's candidate lists (kand_key in fle_shadow.cu).
__host__ __device__ inline unsigned long long q80p_list_key(unsigned int u, int id) {
    if ((u & 0x7fffffffu) == 0u) u = 0u;
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) u << 32) | (unsigned long long) (0xffffffffu - (unsigned int) id);
}
#endif

}  // namespace basalt::kernels
