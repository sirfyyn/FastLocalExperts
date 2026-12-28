// fle_fp4_rest.hpp - FLE code (MIT like the rest of FLE): the second term of an NVFP4 expert (tensors blk.N.ffn_{gate,up,down}_exps.rest2), two more
// bits a weight that turn NVFP4's E2M1 codes into E2M3 values under the block's own UE4M3 scale (relative error of real experts 8.5 % -> 2.1 %).
//
// Layout.  A 64-value block has 16 bytes, four little-endian words, word s for sub-block s (values 16 s .. 16 s + 15).  With u0 / u1 the sub-block's
// two NVFP4 code words (its code bytes 0-3 and 4-7), nibble i of the word holds the field of nibble i of u0 in bits 0-1 and of nibble i of u1 in
// bits 2-3.  Rows are K / 4 bytes, an expert's rows follow each other, experts sit in slots (a table expert -> slot, -1 = no second term).
//
// Value.  c the base code's magnitude (0 .. 7), g its sign bit, f the field (0 .. 3): the E2M3 number with magnitude code 4 c + f - 2 and sign g, times
// the base's scales.  f = 2 is the base value itself, so the word kNeutral stands for "no second term" and gives the base path's bits.  The file never
// has f < 2 at c = 0, which is why the byte-wise arithmetic below needs no borrow.
//
// Two ways to compute it, both exact: the E2M3 code converts to f16 in one instruction (decode tiles), or it is the sum of two E2M1 codes under one
// scale, the second times 1/4 (FP4 tensor cores; exact but for sub-blocks of vanishing scale, see quarter_scales: E2M3's step inside a cell of E2M1 is a power of two, so -2 .. +1 steps are E2M1 values).
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define FLE_REST_HD __host__ __device__ __forceinline__
#else
#define FLE_REST_HD inline
#endif

namespace basalt::kernels::rest {

constexpr int kBlockBytes = 16;               ///< bytes of 64 values
constexpr uint32_t kNeutral = 0xAAAAAAAAu;    ///< every field 2: the base alone

/// The second terms of one layer on the device.  Roles: 0 gate, 1 up, 2 down.
struct Rest {
    const uint8_t* data[3] = {nullptr, nullptr, nullptr};   ///< [n_slot][rows][K / 4], 16-byte aligned; nullptr: the role has none
    const int32_t* slot = nullptr;                          ///< device [2][256]: an expert's slot for gate and up, then for down; -1: no second term
    int n_slot[2] = {0, 0};                                 ///< slots of gate and up, of down
    bool any() const { return slot != nullptr && (data[0] != nullptr || data[1] != nullptr || data[2] != nullptr); }
    bool gate_up() const { return slot != nullptr && (data[0] != nullptr || data[1] != nullptr); }
    bool down() const { return slot != nullptr && data[2] != nullptr; }
};

constexpr int kSlotDown = 256;                ///< where the down roles' slots start in the table

/// The fields that belong to code word u0 / u1 of a sub-block, one in the low two bits of each nibble
FLE_REST_HD uint32_t fields0(uint32_t w) { return w & 0x33333333u; }
FLE_REST_HD uint32_t fields1(uint32_t w) { return (w >> 2) & 0x33333333u; }

/// The E2M3 codes (sign bit 5, exponent bits 3-4, mantissa bits 0-2, a byte each) of the values in the low and the high nibbles of a code word;
/// r: its fields (fields0 / fields1)
FLE_REST_HD void e2m3_bytes(uint32_t u, uint32_t r, uint32_t& lo, uint32_t& hi) {
    constexpr uint32_t M = 0x3C3C3C3Cu;
    lo = (((u << 2) & M) | (r & ~M)) - 0x02020202u;
    hi = (((u >> 2) & M) | ((r >> 4) & ~M)) - 0x02020202u;
}

/// The second FP4 term of a code word's eight values as E2M1 codes: value = E2M1(u) + E2M1(q) / 4 under the same scale.  Per nibble, with c the base
/// magnitude, n = "field below 2" (one or two steps towards zero) and c' = c - n: the step is 1/2, 1 or 2 for c' < 4, 4 .. 5, > 5, that is the E2M1
/// codes 1, 2, 4 for one step and 2, 4, 6 for two; the sign is the base's, flipped by n.
FLE_REST_HD uint32_t second_codes(uint32_t u, uint32_t r) {
    const uint32_t odd = r & 0x11111111u;                        // fields 1 and 3: one step
    const uint32_t neg = ~(r >> 1) & 0x11111111u;                // fields 0 and 1: towards zero
    const uint32_t c = (u & 0x77777777u) - neg;                  // c' (a zero code has field 2 or 3, so no borrow)
    const uint32_t a = (c >> 2) & 0x11111111u;                   // c' >= 4
    const uint32_t b = (c >> 1) & a;                             // c' >= 6
    const uint32_t two = neg & ~odd;                             // two steps
    const uint32_t q0 = odd & ~a;                                // one step of 1/2: code 1
    const uint32_t q1 = (odd & a & ~b) | (two & (~a | b));       // one step of 1: code 2; two of 1/2: 2; two of 2: 6
    const uint32_t q2 = (odd & b) | (two & a);                   // one step of 2: code 4; two of 1: 4; two of 2: 6
    return q0 | q1 << 1 | q2 << 2 | ((u >> 3 ^ neg) & 0x11111111u) << 3;
}

/// The second FP4 term's scale bytes: four UE4M3 bytes (bit 7 clear, no 0x7F) times 1/4, exact from byte 0x18 (scale 1/16) on.  Below that the quarter
/// would leave UE4M3's normal numbers and the byte becomes 0, the second term of such a sub-block is left out: its values are below 1/7600 of what the
/// largest scale of a matrix (448) holds.
FLE_REST_HD uint32_t quarter_scales(uint32_t v) {
    const uint32_t h = (v + 0x68686868u) & 0x80808080u;     // byte >= 0x18
    return (v + 0x70707070u) & (h - (h >> 7));              // byte - 0x10 there, else 0
}

/// (host reference) the value of base code c4 (4 bits) with field f, without the scale
inline double e2m3_value(unsigned c4, unsigned f) {
    const int m = 4 * (int) (c4 & 7u) + (int) f - 2;
    const double v = m < 0 ? 0.0 : m < 16 ? m / 8.0 : m < 24 ? (m - 8) / 4.0 : (m - 16) / 2.0;
    return (c4 & 8u) ? -v : v;
}
/// (host reference) the field of value i (0 .. 15) of a sub-block in its word
inline unsigned field_of(uint32_t w, int i) {
    const int j = i & 7, nib = 2 * (j & 3) + (i >> 3);   // value j sits in byte j & 3 of code word j >> 2, values 8 .. 15 in the high nibbles
    return w >> (4 * nib + (j >= 4 ? 2 : 0)) & 3u;
}

}  // namespace basalt::kernels::rest
