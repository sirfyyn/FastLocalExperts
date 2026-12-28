// q80p_coarse.cuh - FLE code (MIT like the rest of FLE), after the bit planes of Basalt's q80p.cuh (MIT, Copyright (c) 2026 Jesús Gulfo; originated in Strata, MIT):
// the coarse copy of a Q8_0 head that the output head's screen reads (q80_vhead.cu, q80c_*): per 32-value block the fp16 scale and only the top BITS (4 or 3) bits of the codes
// u = q + 128.  The exact rows are read from the Q8_0 rows themselves, which stay on the card, so the copy holds nothing but what the screen reads:
//   4 bits: 18 bytes a block, 1152 a row of 2048 values (Tess: 272.8 MiB for 248320 rows)      3 bits: 14 bytes a block, 896 a row (212.2 MiB)
// against 34 bytes a block of the six-bit planes (515.3 MiB, of which their screen reads 26 bytes a block).
//
// A row of NB blocks: the NB scales, then
//   BITS 4: per block 4 words; word p, byte j: bits 4..7 of value 8 p + j in the low nibble, those of value 8 p + 4 + j in the high one;
//   BITS 3: per block 2 words of bits 6..7 (as q80p.cuh's top plane: word h, byte j holds the 2-bit fields of values 16 h + j, + 4, + 8, + 12), then per block one word of bit 5
//           (byte j, bit v: value 4 v + j).
// A row is a whole number of 128-byte lines for NB = 64.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace basalt::kernels::q80c {

__host__ __device__ constexpr int row_bytes(int nb, int bits) { return (2 + 4 * bits) * nb; }
/// The width of a code's cell in units of q, the q value of the middle of cell 0, and the variance of a value spread evenly over the cell's integers.
template <int BITS> constexpr int kCell = 1 << (8 - BITS);
template <int BITS> constexpr float kMid = (float) (kCell<BITS> - 1) * 0.5f - 128.0f;
constexpr float cell_var(int bits) { return (float) ((1 << (8 - bits)) * (1 << (8 - bits)) - 1) / 12.0f; }

/// Lane L's blocks L + 32 i of a row: load() reads block b = L + 32 i, codes() gives u >> (8 - BITS) of values 4 v .. 4 v + 3 in h[v], one a byte.
template <int BITS, int NB>
struct Row;

template <int NB>
struct Row<4, NB> {
    static constexpr int N = (NB + 31) / 32;
    uint4 nib[N];
    float d[N];
    __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int i, int b) {
        nib[i] = __ldcs(reinterpret_cast<const uint4*>(row + 2 * NB) + b);
        d[i] = __half2float(__ldcs(reinterpret_cast<const half*>(row) + b));
    }
    __device__ __forceinline__ void codes(int i, uint32_t (&h)[8]) const {
        const uint32_t n[4] = {nib[i].x, nib[i].y, nib[i].z, nib[i].w};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            h[2 * p] = n[p] & 0x0F0F0F0Fu;
            h[2 * p + 1] = (n[p] >> 4) & 0x0F0F0F0Fu;
        }
    }
    /// The block's plane words from its codes u (the packer)
    __device__ __forceinline__ static void store(uint8_t* __restrict__ row, int b, const uint8_t (&u)[32]) {
        uint32_t n[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint32_t x = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) x |= (((uint32_t) u[8 * p + j] >> 4) | (((uint32_t) u[8 * p + 4 + j] >> 4) << 4)) << (8 * j);
            n[p] = x;
        }
        reinterpret_cast<uint4*>(row + 2 * NB)[b] = make_uint4(n[0], n[1], n[2], n[3]);
    }
};

template <int NB>
struct Row<3, NB> {
    static constexpr int N = (NB + 31) / 32;
    uint2 top[N];
    uint32_t bit[N];
    float d[N];
    __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int i, int b) {
        top[i] = __ldcs(reinterpret_cast<const uint2*>(row + 2 * NB) + b);
        bit[i] = __ldcs(reinterpret_cast<const uint32_t*>(row + 10 * NB) + b);
        d[i] = __half2float(__ldcs(reinterpret_cast<const half*>(row) + b));
    }
    __device__ __forceinline__ void codes(int i, uint32_t (&h)[8]) const {
        const uint32_t t[2] = {top[i].x, top[i].y};
#pragma unroll
        for (int v = 0; v < 8; ++v) h[v] = (((t[v >> 2] >> (2 * (v & 3))) & 0x03030303u) << 1) | ((bit[i] >> v) & 0x01010101u);
    }
    __device__ __forceinline__ static void store(uint8_t* __restrict__ row, int b, const uint8_t (&u)[32]) {
        uint32_t t[2] = {0u, 0u}, o = 0u;
#pragma unroll
        for (int v = 0; v < 8; ++v)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = u[4 * v + j];
                t[v >> 2] |= (c >> 6) << (8 * j + 2 * (v & 3));
                o |= ((c >> 5) & 1u) << (8 * j + v);
            }
        reinterpret_cast<uint2*>(row + 2 * NB)[b] = make_uint2(t[0], t[1]);
        reinterpret_cast<uint32_t*>(row + 10 * NB)[b] = o;
    }
};

}  // namespace basalt::kernels::q80c
