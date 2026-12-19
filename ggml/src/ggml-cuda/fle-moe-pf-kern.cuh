#pragma once
// fle-moe-pf-kern.cuh - FLE_MOE_PF: gruppierter MoE-Prefill-Kern (P1, Endvariante k1 aus Bench 3, 16.12.2026).
// ERZEUGT von scripts/fle/p1/gen_kern.py aus benches/fle-p1/moe_iq_mma3.cu (Zeilen 41-381 und 383-602, Schalter mit FMP_ vorn,
// Endvariante k1 = SGT 0, WPB 8, MT 2, NTM 16, NG 4, MINB 1; Lade-Warp-Zweig weggelassen). Aenderungen gegen den Bench:
//   - n_items kommt vom Geraet (Arbeitsliste wird auf der Karte gebaut, CUDA-Graph-faehig),
//   - die Ausgabe geht ueber colmap (Spalte -> Slot tok*n_used+sl) direkt in den dst von MUL_MAT_ID,
//   - die Aktivierungen liegen einmal je Zeile (Zeile = Slot / rowdiv: Token bei gate/up, Slot bei down) statt je Slot kopiert;
//     das Laden je Kachel holt jede Spalte ueber colmap aus ihrer Zeile (32 B je Block, d und d*sum per cp.async 4 B).
// Nur von fle-moe-pf.cu eingebunden. Nicht von Hand aendern, sondern den Bench und den Erzeuger.
#include <type_traits>

namespace fle_mpf {
#define FMP_SGT 0
#define FMP_WPB 8
#define FMP_MT 2
#define FMP_NTM 16
#define FMP_NG 4
#define FMP_MINB 1
#define FMP_PW 0
#define FMP_NS 3
#define FMP_ST 1
#define FMP_PF 0
#define FMP_CBS 1
#define FMP_P16K 0
#define FMP_PERM 1
#define FMP_EPI 1
#define FMP_PERS 1
#define FMP_UIB 1
#define FMP_RSF 1
#define FMP_PRE 1
#define FMP_KSP 1
#ifndef FMP_WPB
#define FMP_WPB 4         // Warps je Block
#endif
#ifndef FMP_NG
#define FMP_NG 8          // Token-Kacheln je MMA-Gruppe (Register fuer MMA-Ergebnisse)
#endif
#ifndef FMP_PW
#define FMP_PW 0          // 1: eigener Lade-Warp mit FMP_NS Stufen (mbarrier)
#endif
#ifndef FMP_NS
#define FMP_NS 3
#endif
#ifndef FMP_ST
#define FMP_ST 1          // Stufen je Warp
#endif
#ifndef FMP_NTM
#define FMP_NTM 8         // Token-Kacheln (zu 8) je Arbeitsstueck
#endif
#ifndef FMP_MINB
#define FMP_MINB 2        // __launch_bounds__-Mindestbloecke je SM
#endif
#ifndef FMP_MT
#define FMP_MT 2          // m16-Kacheln je Warp (Zeilen je Warp = 16*FMP_MT)
#endif
#ifndef FMP_SGT
#define FMP_SGT 1         // 1: Vorzeichenmasken aus der Tabelle (LDS.128), 0: gerechnet (ALU)
#endif
#ifndef FMP_PF
#define FMP_PF 0          // 1: naechsten Superblock (Gewichte, Aktivierungen) vorab in den L2 holen
#endif
#ifndef FMP_CBS
#define FMP_CBS 1         // 1: Codebuch + Vorzeichentabelle in Shared Memory
#endif
#ifndef FMP_P16K
#define FMP_P16K 0
#endif
#ifndef FMP_PERM
#define FMP_PERM 1        // 1: k-Permutation (8 aufeinanderfolgende Werte je Lane)
#endif
#ifndef FMP_EPI
#define FMP_EPI 1         // 1: 1,5*2^23-Trick statt I2F
#endif
#ifndef FMP_PERS
#define FMP_PERS 1        // 1: persistent (Gitter = SMs x Belegung, Schritt gridDim)
#endif
#ifndef FMP_UIB
#define FMP_UIB 1
#endif
constexpr int kUIB = FMP_UIB;

enum { F_IQ3_S, F_IQ3_XXS, F_IQ2_S, F_IQ2_XS, F_IQ2_XXS, F_Q4_K, F_Q5_K, F_IQ4_XS };
// bpb: Bytes je Superblock; p16: Skala je 16; mn: Minimum (K-Quants); perm: k-Permutation; gb: Codebuch-Bytes; sgn: Eintraege Vorzeichentabelle
template <int F> struct Fmt;
template <> struct Fmt<F_IQ3_S>   { static constexpr int bpb = 110; static constexpr bool p16 = false, mn = false, perm = FMP_PERM; static constexpr int gb = 512 * 4,  sgn = 256; };
template <> struct Fmt<F_IQ3_XXS> { static constexpr int bpb = 98;  static constexpr bool p16 = false, mn = false, perm = FMP_PERM; static constexpr int gb = 256 * 4,  sgn = 128; };
template <> struct Fmt<F_IQ2_S>   { static constexpr int bpb = 82;  static constexpr bool p16 = true,  mn = false, perm = FMP_PERM && !FMP_P16K; static constexpr int gb = 1024 * 8, sgn = 256; };
template <> struct Fmt<F_IQ2_XS>  { static constexpr int bpb = 74;  static constexpr bool p16 = true,  mn = false, perm = FMP_PERM && !FMP_P16K; static constexpr int gb = 512 * 8,  sgn = 128; };
template <> struct Fmt<F_IQ2_XXS> { static constexpr int bpb = 66;  static constexpr bool p16 = false, mn = false, perm = FMP_PERM; static constexpr int gb = 256 * 8,  sgn = 128; };
template <> struct Fmt<F_Q4_K>    { static constexpr int bpb = 144; static constexpr bool p16 = false, mn = true,  perm = FMP_PERM; static constexpr int gb = 0, sgn = 0; };
template <> struct Fmt<F_Q5_K>    { static constexpr int bpb = 176; static constexpr bool p16 = false, mn = true,  perm = FMP_PERM; static constexpr int gb = 0, sgn = 0; };
template <> struct Fmt<F_IQ4_XS>  { static constexpr int bpb = 136; static constexpr bool p16 = false, mn = false, perm = false; static constexpr int gb = 0, sgn = 0; };
#ifndef FMP_RSF
#define FMP_RSF 1
#endif
__host__ __device__ constexpr int rs_of(int ch) { return (FMP_RSF && ((ch + 1) & 1) == 0 ? ch + 2 : ch + 1) * 16; }
template <int F> __host__ __device__ constexpr int tab_bytes() { return FMP_CBS ? (Fmt<F>::gb + (FMP_SGT ? Fmt<F>::sgn * 16 : 0)) : 0; }

__device__ __forceinline__ void mma_s8(int* d, int a0, int a1, int a2, int a3, int b0, int b1, int c) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c), "r"(c), "r"(c), "r"(c));
}
__device__ __forceinline__ void mma_k16(int* d, int a0, int a1, int b0, int c) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(c), "r"(c), "r"(c), "r"(c));
}
__device__ __forceinline__ void cp16(void* s, const void* g) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(g));
}
__device__ __forceinline__ void cp4(void* s, const void* g) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(sa), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }

__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ uint2 ld64(const uint8_t* p) { return *(const uint2*) p; }   // p 8-B-ausgerichtet
__device__ __forceinline__ float ldh(const uint8_t* p) { return __half2float(*(const __half*) p); }
__host__ __device__ __forceinline__ uint32_t smask(uint32_t s4) { return ((s4 * 0x00204081u) & 0x01010101u) * 0xFFu; }
__device__ __forceinline__ int sgn4(uint32_t v, uint32_t s4) {   // ohne Tabelle: (v ^ m) + e, gueltig fuer Gitterwerte >= 1
    const uint32_t e = (s4 * 0x00204081u) & 0x01010101u;
    return (int) ((v ^ (e * 0xFFu)) + e);
}
__device__ __forceinline__ void sgn8(uint32_t g0, uint32_t g1, uint32_t sbyte, const uint4* sgt, int& v0, int& v1) {
#if FMP_CBS
    const uint4 S = sgt[sbyte];
    v0 = (int) ((g0 ^ S.x) + S.z);
    v1 = (int) ((g1 ^ S.y) + S.w);
#else
    v0 = sgn4(g0, sbyte & 15);
    v1 = sgn4(g1, sbyte >> 4);
#endif
}

struct Tab { const uint32_t* g32; const uint2* g64; const uint4* sg; uint32_t kv[4]; };
// Je Zeile und Superblock einmal geladen (FMP_PRE=1): Skala d (dmin), dazu bis zu 4 Woerter (hohe Bits, Skalen je 32)
struct Pre { float d, dm; uint32_t w0, w1, w2, w3; };
#ifndef FMP_PRE
#define FMP_PRE 1
#endif
#ifndef FMP_SGT
#define FMP_SGT 1         // 1: Vorzeichenmasken aus der Tabelle (LDS.128), 0: gerechnet (ALU)
#endif
#ifndef FMP_KSP
#define FMP_KSP 1
#endif
__device__ __forceinline__ uint32_t ksg(uint32_t i) {
#if FMP_KSP
    return i | ((__popc(i) & 1) << 7);
#else
    return ksigns_iq2xs[i];
#endif
}
__device__ __forceinline__ uint32_t byte8(uint32_t w0, uint32_t w1, int ib) { return ((ib < 4 ? w0 : w1) >> (8 * (ib & 3))) & 0xFF; }
__device__ __forceinline__ void sgn8t(uint32_t g0, uint32_t g1, uint32_t s8, const uint4* sgt, int& v0, int& v1) {
#if FMP_CBS && FMP_SGT
    const uint4 S = sgt[s8];
    v0 = (int) ((g0 ^ S.x) + S.z);
    v1 = (int) ((g1 ^ S.y) + S.w);
#else
    v0 = sgn4(g0, s8 & 15);
    v1 = sgn4(g1, s8 >> 4);
#endif
}

template <int F> __device__ __forceinline__ Pre pre(const uint8_t* b) {
    Pre P; P.d = ldh(b); P.dm = 0.f; P.w0 = P.w1 = P.w2 = P.w3 = 0;
    if (F == F_IQ3_S) { P.w0 = ld32(b + 66); P.w1 = ld32(b + 70); P.w2 = ld32(b + 106); }
    if (F == F_IQ2_S) { P.w0 = ld32(b + 66); P.w1 = ld32(b + 70); P.w2 = ld32(b + 74); P.w3 = ld32(b + 78); }
    if (F == F_IQ2_XS) { P.w0 = ld32(b + 66); P.w1 = ld32(b + 70); }
    if (F == F_Q4_K || F == F_Q5_K) { P.dm = ldh(b + 2); }
    if (F == F_IQ4_XS) { P.w0 = ld16(b + 2); P.w1 = ld32(b + 4); }
    return P;
}

// Entpacken (FMP_PERM=1): Lane t haelt Werte 8t..8t+7 des 32er-Blocks ib: v0 -> MMA-Plaetze 4t..4t+3, v1 -> 16+4t..16+4t+3.
// s0/s1: Skala (bei p16 s0 fuer Werte 0..15, s1 fuer 16..31), mn: Minimum (K-Quants)
template <int F> __device__ __forceinline__ void up(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn);

template <> __device__ __forceinline__ void up<F_IQ3_S>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const uint32_t q = ld16(b + 2 + 8 * ib + 2 * t);
#if FMP_PRE
    const uint32_t h = byte8(P.w0, P.w1, ib);
    const int sc = (P.w2 >> (4 * ib)) & 15;
    const float d = P.d;
#else
    const uint32_t h = b[66 + ib];
    const int sc = (b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
    const float d = ldh(b);
#endif
    const uint32_t i0 = (q & 0xFF) | ((h << (8 - 2 * t)) & 0x100);
    const uint32_t i1 = (q >> 8) | ((h << (7 - 2 * t)) & 0x100);
#if FMP_CBS
    const uint32_t g0 = T.g32[i0], g1 = T.g32[i1];
#else
    const uint32_t g0 = iq3s_grid[i0], g1 = iq3s_grid[i1];
#endif
    sgn8t(g0, g1, b[74 + 4 * ib + t], T.sg, v0, v1);
    s0 = s1 = d * (float) (1 + 2 * sc);
    mn = 0.f;
}
template <> __device__ __forceinline__ void up<F_IQ3_XXS>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const uint32_t q = ld16(b + 2 + 8 * ib + 2 * t);
    const uint32_t aux = ld32(b + 66 + 4 * ib);
    const uint32_t si = (aux >> (7 * t)) & 127;
#if FMP_CBS
    const uint32_t g0 = T.g32[q & 0xFF], g1 = T.g32[q >> 8];
#else
    const uint32_t g0 = iq3xxs_grid[q & 0xFF], g1 = iq3xxs_grid[q >> 8];
#endif
#if FMP_CBS && FMP_SGT
    sgn8t(g0, g1, si, T.sg, v0, v1);
#else
    const uint32_t s8 = ksg(si);
    v0 = sgn4(g0, s8 & 15); v1 = sgn4(g1, s8 >> 4);
#endif
    s0 = s1 = (FMP_PRE ? P.d : ldh(b)) * (0.5f + (float) (aux >> 28)) * 0.5f;
    mn = 0.f;
}
template <> __device__ __forceinline__ void up<F_IQ2_XXS>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const uint8_t* p = b + 2 + 8 * ib;
    const uint32_t aux = ld32(p + 4);
    const uint32_t si = (aux >> (7 * t)) & 127;
#if FMP_CBS
    const uint2 G = T.g64[p[t]];
#else
    const uint64_t G64 = iq2xxs_grid[p[t]]; const uint2 G = make_uint2((uint32_t) G64, (uint32_t) (G64 >> 32));
#endif
#if FMP_CBS && FMP_SGT
    sgn8t(G.x, G.y, si, T.sg, v0, v1);
#else
    const uint32_t s8 = ksg(si);
    v0 = sgn4(G.x, s8 & 15); v1 = sgn4(G.y, s8 >> 4);
#endif
    s0 = s1 = (FMP_PRE ? P.d : ldh(b)) * (0.5f + (float) (aux >> 28)) * 0.25f;
    mn = 0.f;
}
template <> __device__ __forceinline__ void up<F_IQ2_XS>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const uint32_t w = ld16(b + 2 + 2 * (4 * ib + t));
#if FMP_CBS
    const uint2 G = T.g64[w & 511];
#else
    const uint64_t G64 = iq2xs_grid[w & 511]; const uint2 G = make_uint2((uint32_t) G64, (uint32_t) (G64 >> 32));
#endif
#if FMP_CBS && FMP_SGT
    sgn8t(G.x, G.y, w >> 9, T.sg, v0, v1);
#else
    const uint32_t s8 = ksg(w >> 9);
    v0 = sgn4(G.x, s8 & 15); v1 = sgn4(G.y, s8 >> 4);
#endif
    const uint32_t sc = FMP_PRE ? byte8(P.w0, P.w1, ib) : b[66 + ib];
    const float d = FMP_PRE ? P.d : ldh(b);
    s0 = d * (0.5f + (float) (sc & 15)) * 0.25f;
    s1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
    mn = 0.f;
}
template <> __device__ __forceinline__ void up<F_IQ2_S>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const uint32_t h = FMP_PRE ? byte8(P.w0, P.w1, ib) : b[66 + ib];
    const uint32_t idx = b[2 + 4 * ib + t] | ((h << (8 - 2 * t)) & 0x300);
    const uint32_t s8 = b[2 + 32 + 4 * ib + t];
#if FMP_CBS
    const uint2 G = T.g64[idx];
#else
    const uint64_t G64 = iq2s_grid[idx]; const uint2 G = make_uint2((uint32_t) G64, (uint32_t) (G64 >> 32));
#endif
    sgn8t(G.x, G.y, s8, T.sg, v0, v1);
    const uint32_t sc = FMP_PRE ? byte8(P.w2, P.w3, ib) : b[74 + ib];
    const float d = FMP_PRE ? P.d : ldh(b);
    s0 = d * (0.5f + (float) (sc & 15)) * 0.25f;
    s1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
    mn = 0.f;
}

template <int F> __device__ __forceinline__ void up_nat16(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1) {
    const int e0 = t >> 1, e1 = 2 + (t >> 1), hf = t & 1;
    uint32_t i0, i1, s80, s81, sc;
    if (F == F_IQ2_S) {
        const uint32_t h = FMP_PRE ? byte8(P.w0, P.w1, ib) : b[66 + ib];
        i0 = b[2 + 4 * ib + e0] | ((h << (8 - 2 * e0)) & 0x300);
        i1 = b[2 + 4 * ib + e1] | ((h << (8 - 2 * e1)) & 0x300);
        s80 = b[2 + 32 + 4 * ib + e0]; s81 = b[2 + 32 + 4 * ib + e1];
        sc = FMP_PRE ? byte8(P.w2, P.w3, ib) : b[74 + ib];
    } else {
        const uint32_t w0 = ld16(b + 2 + 2 * (4 * ib + e0)), w1 = ld16(b + 2 + 2 * (4 * ib + e1));
        i0 = w0 & 511; i1 = w1 & 511; s80 = ksg(w0 >> 9); s81 = ksg(w1 >> 9);
        sc = FMP_PRE ? byte8(P.w0, P.w1, ib) : b[66 + ib];
    }
    const uint2 G0 = T.g64[i0], G1 = T.g64[i1];
    v0 = sgn4(hf ? G0.y : G0.x, (s80 >> (4 * hf)) & 15);
    v1 = sgn4(hf ? G1.y : G1.x, (s81 >> (4 * hf)) & 15);
    const float d = FMP_PRE ? P.d : ldh(b);
    s0 = d * (0.5f + (float) (sc & 15)) * 0.25f;
    s1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
}
__device__ __forceinline__ void kscale(const uint8_t* q, int j, int& sc, int& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
template <> __device__ __forceinline__ void up<F_Q4_K>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const float d = FMP_PRE ? P.d : ldh(b), dmin = FMP_PRE ? P.dm : ldh(b + 2);
    int sc, m; kscale(b + 4, ib, sc, m);
    const int sh = 4 * (ib & 1);
    const uint2 q = ld64(b + 16 + 32 * (ib >> 1) + 8 * t);
    v0 = (int) ((q.x >> sh) & 0x0F0F0F0F);
    v1 = (int) ((q.y >> sh) & 0x0F0F0F0F);
    s0 = s1 = d * (float) sc;
    mn = dmin * (float) m;
}
template <> __device__ __forceinline__ void up<F_Q5_K>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const float d = FMP_PRE ? P.d : ldh(b), dmin = FMP_PRE ? P.dm : ldh(b + 2);
    int sc, m; kscale(b + 4, ib, sc, m);
    const int sh = 4 * (ib & 1);
    const uint2 q = ld64(b + 48 + 32 * (ib >> 1) + 8 * t);
    const uint2 qh = ld64(b + 16 + 8 * t);
    v0 = (int) (((q.x >> sh) & 0x0F0F0F0F) | (((qh.x >> ib) & 0x01010101) << 4));
    v1 = (int) (((q.y >> sh) & 0x0F0F0F0F) | (((qh.y >> ib) & 0x01010101) << 4));
    s0 = s1 = d * (float) sc;
    mn = dmin * (float) m;
}
// IQ4_XS ohne Permutation: Nibble-Tabelle per __byte_perm aus vier Registern (wie ggml get_int_from_table_16)
__device__ __forceinline__ int2 tab16(uint32_t q4, const uint32_t* tb) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t s = 16 * i;
        const uint32_t lo = __byte_perm(tb[0], tb[1], q4 >> s), hi = __byte_perm(tb[2], tb[3], q4 >> s);
        tmp[i] = __byte_perm(lo, hi, sel >> s);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}
template <> __device__ __forceinline__ void up<F_IQ4_XS>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
#if FMP_PRE
    const int ls = ((P.w1 >> (4 * ib)) & 15) | (((P.w0 >> (2 * ib)) & 3) << 4);
    const float d = P.d;
#else
    const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((ld16(b + 2) >> (2 * ib)) & 3) << 4);
    const float d = ldh(b);
#endif
    const uint32_t q4 = ld32(b + 8 + 16 * ib + 4 * t);
    const int2 v = tab16(q4, T.kv);
    v0 = v.x; v1 = v.y;
    s0 = s1 = d * (float) (ls - 32);
    mn = 0.f;
}

template <int F> __device__ void lade_tab(uint8_t* smt) {
    if (!FMP_CBS || Fmt<F>::gb == 0) return;
    const uint32_t* src;
    if (F == F_IQ3_S) src = (const uint32_t*) iq3s_grid;
    else if (F == F_IQ3_XXS) src = (const uint32_t*) iq3xxs_grid;
    else if (F == F_IQ2_XXS) src = (const uint32_t*) iq2xxs_grid;
    else if (F == F_IQ2_XS) src = (const uint32_t*) iq2xs_grid;
    else src = (const uint32_t*) iq2s_grid;
    for (int i = threadIdx.x; i < Fmt<F>::gb / 4; i += blockDim.x) ((uint32_t*) smt)[i] = src[i];
    uint4* sg = (uint4*) (smt + Fmt<F>::gb);
    for (int i = threadIdx.x; i < (FMP_SGT ? Fmt<F>::sgn : 0); i += blockDim.x) {
        const uint32_t s8 = Fmt<F>::sgn == 256 ? (uint32_t) i : (uint32_t) ksigns_iq2xs[i];
        const uint32_t m0 = smask(s8 & 15), m1 = smask(s8 >> 4);
        sg[i] = make_uint4(m0, m1, m0 & 0x01010101u, m1 & 0x01010101u);
    }
}

template <int K, typename Fn> __device__ __forceinline__ void disp(int n, Fn&& f) {   // ntl zur Uebersetzungszeit (MMA vor Epilog buendeln)
    if constexpr (K >= 1) {
        if (n == K) f(std::integral_constant<int, K>{});
        else disp<K - 1>(n, f);
    }
}

// Arbeitsstueck: {Experte, Zeilenblock (FMP_WPB*16*FMP_MT), erste Token-Kachel (8), Kacheln (<= FMP_NTM)}
template <int F>
__global__ __launch_bounds__(FMP_WPB * 32, FMP_MINB) void grouped_iq(const uint8_t* __restrict__ W, int row_bytes, int N, int K, const int4* __restrict__ items,
                                                  const int* __restrict__ n_items_p, const uint2* __restrict__ X, const float2* __restrict__ DX2,
                                                  const float2* __restrict__ SX2, float* __restrict__ Y,
                                                  const int* __restrict__ colmap, int n_used, size_t nb1f, size_t nb2f, int rowdiv) {
    const int n_items = *n_items_p;
    constexpr int BPB = Fmt<F>::bpb, CH = (BPB + 29) / 16, RS = rs_of(CH), TB = tab_bytes<F>(), NTH = FMP_WPB * 32;
    extern __shared__ __align__(16) uint8_t sm[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    lade_tab<F>(sm);
    Tab T;
    T.g32 = (const uint32_t*) sm; T.g64 = (const uint2*) sm; T.sg = (const uint4*) (sm + Fmt<F>::gb);
#pragma unroll
    for (int i = 0; i < 4; ++i) T.kv[i] = F == F_IQ4_XS ? ((const uint32_t*) kvalues_iq4nl)[i] : 0u;
    uint8_t* const wsm = sm + TB;
    const int KB = K / 256, KS = K / 32;
    uint8_t* buf = wsm + warp * FMP_ST * (16 * FMP_MT) * RS;
    constexpr int XT = FMP_NTM * 8 * 32;
    uint2* xs = (uint2*) (wsm + FMP_WPB * FMP_ST * (16 * FMP_MT) * RS);
    float2* dxs = (float2*) (xs + FMP_ST * XT);
    float2* sxs = dxs + FMP_ST * FMP_NTM * 32;
    if (TB) __syncthreads();
#if FMP_EPI
    constexpr int CI = 0x4B400000;
    constexpr float CF = 12582912.f;
#else
    constexpr int CI = 0;
    constexpr float CF = 0.f;
#endif
    // Laden eines Superblocks j eines Arbeitsstuecks in Stufe s: Gewichte je Warp, Aktivierungen je Block
    auto stage_all = [&](const int4 itx, int j, int s) {
        const int r0x = itx.y * (FMP_WPB * 16 * FMP_MT) + warp * (16 * FMP_MT);
        const size_t rbx = ((size_t) itx.x * N + r0x) * (size_t) row_bytes;
        uint8_t* dst = buf + s * (16 * FMP_MT) * RS;
        for (int idx = lane; idx < (16 * FMP_MT) * CH; idx += 32) {
            const int r = idx / CH, c = idx - r * CH;
            const size_t off = rbx + (size_t) r * row_bytes + (size_t) j * BPB;
            cp16(dst + r * RS + c * 16, W + (off & ~(size_t) 15) + c * 16);
        }
        const int tl0 = itx.z, nt = itx.w;
        for (int c = threadIdx.x; c < nt * 128; c += NTH) {   // je Kachel 8 Bloecke x 8 Spalten x 32 B, Quelle je Spalte ihre Zeile
            const int n = c >> 7, w = c & 127, ib = w >> 4, tc = (w >> 1) & 7, hf = w & 1;
            const int sl = colmap[(tl0 + n) * 8 + tc];
            const size_t row = sl < 0 ? 0 : (size_t) (sl / rowdiv);
            cp16((uint8_t*) (xs + s * XT + n * 256) + w * 16, (const uint8_t*) X + (row * KS + j * 8 + ib) * 32 + hf * 16);
        }
        for (int c = threadIdx.x; c < nt * 64; c += NTH) {
            const int n = c >> 6, ib = (c >> 3) & 7, tc = c & 7;
            const int sl = colmap[(tl0 + n) * 8 + tc];
            const size_t row = sl < 0 ? 0 : (size_t) (sl / rowdiv);
            cp4((float*) (dxs + s * FMP_NTM * 32 + n * 32) + ib * 8 + tc, (const float*) DX2 + row * KS + j * 8 + ib);
            if (Fmt<F>::mn)
                cp4((float*) (sxs + s * FMP_NTM * 32 + n * 32) + ib * 8 + tc, (const float*) SX2 + row * KS + j * 8 + ib);
        }
    };
    // L2-Vorabruf eines Superblocks: je Gewichtszeile Anfang und Ende, Aktivierungen je Kachel 2 KB
    auto pf_all = [&](const int4 itx, int j) {
        const int r0x = itx.y * (FMP_WPB * 16 * FMP_MT) + warp * (16 * FMP_MT);
        const size_t rbx = ((size_t) itx.x * N + r0x) * (size_t) row_bytes;
        for (int idx = lane; idx < (16 * FMP_MT) * 2; idx += 32) {
            const size_t off = rbx + (size_t) (idx >> 1) * row_bytes + (size_t) j * BPB + (idx & 1) * (BPB - 1);
            asm volatile("prefetch.global.L2 [%0];" ::"l"(W + off));
        }
        for (int c = threadIdx.x; c < itx.w * 16; c += NTH) {
            const int n = c >> 4, w = c & 15;
            asm volatile("prefetch.global.L2 [%0];" ::"l"((const uint8_t*) (X + ((size_t) (itx.z + n) * KS + j * 8) * 32) + w * 128));
        }
    };
    const int GS = FMP_PERS ? gridDim.x : n_items;
    int sidx = 0;
    int4 itc = blockIdx.x < n_items ? items[blockIdx.x] : make_int4(0, 0, 0, 0);
    if (FMP_ST == 2 && blockIdx.x < n_items) { stage_all(itc, 0, 0); cp_commit(); }
    for (int bi = blockIdx.x; bi < n_items; bi += GS) {
        const int4 it = itc;
        const int e = it.x, r0 = it.y * (FMP_WPB * 16 * FMP_MT) + warp * (16 * FMP_MT), tile0 = it.z, ntl = it.w;
        const size_t rowbase = ((size_t) e * N + r0) * (size_t) row_bytes;
        const bool hat_naechstes = bi + GS < n_items;
        const int4 itn = hat_naechstes ? items[bi + GS] : it;
        float acc[FMP_MT][FMP_NTM][4];
#pragma unroll
        for (int m = 0; m < FMP_MT; ++m)
#pragma unroll
            for (int n = 0; n < FMP_NTM; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.f;

        for (int j = 0; j < KB; ++j) {
            const int s = FMP_ST == 2 ? sidx : 0;
            if (FMP_ST == 2) {   // naechsten Superblock vorab laden, auch ueber die Grenze des Arbeitsstuecks (XP)
                if (j + 1 < KB) stage_all(it, j + 1, sidx ^ 1);
                else if (hat_naechstes) stage_all(itn, 0, sidx ^ 1);
                cp_commit();
                cp_wait1();
            } else {
                stage_all(it, j, 0);
                cp_commit();
                if (FMP_PF) {
                    if (j + 1 < KB) pf_all(it, j + 1);
                    else if (hat_naechstes) pf_all(itn, 0);
                }
                cp_wait0();
            }
            __syncthreads();
            const uint8_t* sb = buf + s * (16 * FMP_MT) * RS;
            const uint8_t* pr[2 * FMP_MT];
#pragma unroll
            for (int i = 0; i < 2 * FMP_MT; ++i) {
                const int row = g + 8 * i;
                pr[i] = sb + row * RS + (int) ((rowbase + (size_t) row * row_bytes + (size_t) j * BPB) & 15);
            }
            Pre P[2 * FMP_MT];
#pragma unroll
            for (int i = 0; i < 2 * FMP_MT; ++i) P[i] = pre<F>(pr[i]);
            const uint2* xss = xs + s * XT;
            const float2* dxss = dxs + s * FMP_NTM * 32;
            const float2* sxss = sxs + s * FMP_NTM * 32;
            auto body = [&](auto NTc) {
                constexpr int NT = decltype(NTc)::value;
#pragma unroll kUIB
                for (int ib = 0; ib < 8; ++ib) {
                    int v0[2 * FMP_MT], v1[2 * FMP_MT]; float s0[2 * FMP_MT], s1[2 * FMP_MT], mn[2 * FMP_MT];
#pragma unroll
                    for (int i = 0; i < 2 * FMP_MT; ++i) {
                        if (FMP_P16K && Fmt<F>::p16) { up_nat16<F>(pr[i], ib, t, T, P[i], v0[i], v1[i], s0[i], s1[i]); mn[i] = 0.f; }
                        else up<F>(pr[i], ib, t, T, P[i], v0[i], v1[i], s0[i], s1[i], mn[i]);
                    }
                    int a0[2 * FMP_MT], a1[2 * FMP_MT], b0[2 * FMP_MT], b1[2 * FMP_MT];
                    if (Fmt<F>::p16 && !FMP_P16K) {
#pragma unroll
                        for (int i = 0; i < 2 * FMP_MT; ++i) {
                            a0[i] = t < 2 ? v0[i] : 0; a1[i] = t < 2 ? v1[i] : 0;
                            b0[i] = t < 2 ? 0 : v0[i]; b1[i] = t < 2 ? 0 : v1[i];
                        }
                    }
#pragma unroll
                    for (int n0 = 0; n0 < NT; n0 += FMP_NG) {   // Gruppen zu FMP_NG Kacheln: erst alle MMA, dann der Epilog
                        constexpr int G2 = FMP_NG;
                        uint2 xb[G2]; float2 dx[G2], sx[G2];
                        int d1[G2][FMP_MT][4], d2[G2][FMP_MT][4];
#pragma unroll
                        for (int q = 0; q < G2; ++q) {
                            const int n = n0 + q;
                            if (n < NT) {
                                xb[q] = xss[(n * 8 + ib) * 32 + lane];
                                dx[q] = dxss[(n * 8 + ib) * 4 + t];
                                sx[q] = Fmt<F>::mn ? sxss[(n * 8 + ib) * 4 + t] : make_float2(0.f, 0.f);
                            }
                        }
#pragma unroll
                        for (int q = 0; q < G2; ++q)
#pragma unroll
                            for (int m = 0; m < FMP_MT; ++m) {
                                if (n0 + q < NT) {
                                    const int A = 2 * m, B = 2 * m + 1;
                                    if (Fmt<F>::p16 && FMP_P16K) {
                                        mma_k16(d1[q][m], v0[A], v0[B], (int) xb[q].x, CI);
                                        mma_k16(d2[q][m], v1[A], v1[B], (int) xb[q].y, CI);
                                    } else if (Fmt<F>::p16) {
                                        mma_s8(d1[q][m], a0[A], a0[B], a1[A], a1[B], (int) xb[q].x, (int) xb[q].y, CI);
                                        mma_s8(d2[q][m], b0[A], b0[B], b1[A], b1[B], (int) xb[q].x, (int) xb[q].y, CI);
                                    } else {
                                        mma_s8(d1[q][m], v0[A], v0[B], v1[A], v1[B], (int) xb[q].x, (int) xb[q].y, CI);
                                    }
                                }
                            }
#pragma unroll
                        for (int q = 0; q < G2; ++q)
#pragma unroll
                            for (int m = 0; m < FMP_MT; ++m) {
                                const int n = n0 + q;
                                if (n < NT) {
                                    const int A = 2 * m, B = 2 * m + 1;
                                    const float sc[4] = {s0[A] * dx[q].x, s0[A] * dx[q].y, s0[B] * dx[q].x, s0[B] * dx[q].y};
#pragma unroll
                                    for (int i = 0; i < 4; ++i) {
#if FMP_EPI
                                        const float f = __int_as_float(d1[q][m][i]) - CF;
#else
                                        const float f = (float) d1[q][m][i];
#endif
                                        acc[m][n][i] = fmaf(f, sc[i], acc[m][n][i]);
                                    }
                                    if (Fmt<F>::p16) {
                                        const float sc2[4] = {s1[A] * dx[q].x, s1[A] * dx[q].y, s1[B] * dx[q].x, s1[B] * dx[q].y};
#pragma unroll
                                        for (int i = 0; i < 4; ++i) {
#if FMP_EPI
                                            const float f = __int_as_float(d2[q][m][i]) - CF;
#else
                                            const float f = (float) d2[q][m][i];
#endif
                                            acc[m][n][i] = fmaf(f, sc2[i], acc[m][n][i]);
                                        }
                                    }
                                    if (Fmt<F>::mn) {
                                        acc[m][n][0] = fmaf(-mn[A], sx[q].x, acc[m][n][0]);
                                        acc[m][n][1] = fmaf(-mn[A], sx[q].y, acc[m][n][1]);
                                        acc[m][n][2] = fmaf(-mn[B], sx[q].x, acc[m][n][2]);
                                        acc[m][n][3] = fmaf(-mn[B], sx[q].y, acc[m][n][3]);
                                    }
                                }
                            }
                    }
                }
            };
            disp<FMP_NTM>(ntl, body);
            __syncthreads();
            sidx ^= 1;
        }
#pragma unroll
        for (int m = 0; m < FMP_MT; ++m)
#pragma unroll
            for (int n = 0; n < FMP_NTM; ++n) {
                if (n < ntl) {
                    const int row = r0 + m * 16 + g;
                    const int col = (tile0 + n) * 8 + 2 * t;
                    const int s0 = colmap[col], s1 = colmap[col + 1];
                    if (s0 >= 0) {
                        float* y = Y + (size_t) (s0 / n_used) * nb2f + (size_t) (s0 % n_used) * nb1f;
                        y[row] = acc[m][n][0];
                        y[row + 8] = acc[m][n][2];
                    }
                    if (s1 >= 0) {
                        float* y = Y + (size_t) (s1 / n_used) * nb2f + (size_t) (s1 % n_used) * nb1f;
                        y[row] = acc[m][n][1];
                        y[row + 8] = acc[m][n][3];
                    }
                }
            }
        itc = itn;
    }
}
} // namespace fle_mpf
