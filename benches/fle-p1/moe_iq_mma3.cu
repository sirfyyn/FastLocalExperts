// benches/fle-p1/moe_iq_mma3.cu - P1 Bench 3 (16.12.2026): Folge von moe_iq_mma.cu (Bench 2), gezielt auf die gemessenen Grenzen:
//   1. weniger Anweisungen je MMA:
//      - Codebuch (grid) und Vorzeichenmasken in Shared Memory (CBS=1) statt aus dem globalen Speicher,
//      - k-Permutation (PERM): jede Lane haelt 8 aufeinanderfolgende Werte eines 32er-Blocks, also genau einen bzw. zwei ganze
//        Codebuch-Eintraege mit EINEM Vorzeichenbyte; die Aktivierungen (B-Fragment) werden gleich permutiert (Skalarprodukt unveraendert),
//      - Vorzeichen fuer 8 Werte mit einem 16-B-Tabellenzugriff ({m_lo, m_hi, m_lo & 0x01.., m_hi & 0x01..}) und (v ^ m) + e (SGT=1),
//      - Epilog mit dem 1,5*2^23-Trick (EPI=1): MMA startet bei 0x4B400000, dann FADD statt I2F (I2F laeuft nur mit Viertelrate),
//      - K-Quants: 8 Werte je Lane mit einem 64-Bit-Zugriff.
//   2. groessere Stuecke fuer heisse Experten (MT x NTM), Arbeitsliste LPT, persistenter Kern (PERS=1: Gitter = SMs x Belegung).
//   3. (Schalter ST) Stufen.
//   4. ub 4096: P1C_CAT=4 setzt einen 4096er-Ubatch aus vier aufeinanderfolgenden 1024ern zusammen (Auswahl je Token haengt nicht vom Ubatch ab).
// Gegenueber und Bezug wie Bench 2: ggml MUL_MAT_ID (mmq) auf denselben Gewichten/ids/Aktivierungen, dequant + FP32 (double) auf der CPU.
//
// Bau:  nvcc -O3 -arch=sm_120a -std=c++17 -I ggml/include -I ggml/src moe_iq_mma3.cu -L BUILD/bin -lggml -lggml-base -lggml-cuda
// Lauf: moe_iq_mma3 ROUTER.bin UB UIDX [FALL]     (P1C_CAT=4 mit dem ub-1024-Router fuer ub 4096)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <type_traits>
#include <fcntl.h>
#include <unistd.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s: %s (Z. %d)\n", #x, cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

#ifndef WPB
#define WPB 4         // Warps je Block
#endif
#ifndef NG
#define NG 8          // Token-Kacheln je MMA-Gruppe (Register fuer MMA-Ergebnisse)
#endif
#ifndef PW
#define PW 0          // 1: eigener Lade-Warp mit NS Stufen (mbarrier)
#endif
#ifndef NS
#define NS 3
#endif
#ifndef ST
#define ST 1          // Stufen je Warp
#endif
#ifndef NTM
#define NTM 8         // Token-Kacheln (zu 8) je Arbeitsstueck
#endif
#ifndef MINB
#define MINB 2        // __launch_bounds__-Mindestbloecke je SM
#endif
#ifndef MT
#define MT 2          // m16-Kacheln je Warp (Zeilen je Warp = 16*MT)
#endif
#ifndef SGT
#define SGT 1         // 1: Vorzeichenmasken aus der Tabelle (LDS.128), 0: gerechnet (ALU)
#endif
#ifndef PF
#define PF 0          // 1: naechsten Superblock (Gewichte, Aktivierungen) vorab in den L2 holen
#endif
#ifndef CBS
#define CBS 1         // 1: Codebuch + Vorzeichentabelle in Shared Memory
#endif
#ifndef P16K
#define P16K 0
#endif
#ifndef PERM
#define PERM 1        // 1: k-Permutation (8 aufeinanderfolgende Werte je Lane)
#endif
#ifndef EPI
#define EPI 1         // 1: 1,5*2^23-Trick statt I2F
#endif
#ifndef PERS
#define PERS 1        // 1: persistent (Gitter = SMs x Belegung, Schritt gridDim)
#endif
#ifndef UIB
#define UIB 1
#endif
constexpr int kUIB = UIB;

enum { F_IQ3_S, F_IQ3_XXS, F_IQ2_S, F_IQ2_XS, F_IQ2_XXS, F_Q4_K, F_Q5_K, F_IQ4_XS };
// bpb: Bytes je Superblock; p16: Skala je 16; mn: Minimum (K-Quants); perm: k-Permutation; gb: Codebuch-Bytes; sgn: Eintraege Vorzeichentabelle
template <int F> struct Fmt;
template <> struct Fmt<F_IQ3_S>   { static constexpr int bpb = 110; static constexpr bool p16 = false, mn = false, perm = PERM; static constexpr int gb = 512 * 4,  sgn = 256; };
template <> struct Fmt<F_IQ3_XXS> { static constexpr int bpb = 98;  static constexpr bool p16 = false, mn = false, perm = PERM; static constexpr int gb = 256 * 4,  sgn = 128; };
template <> struct Fmt<F_IQ2_S>   { static constexpr int bpb = 82;  static constexpr bool p16 = true,  mn = false, perm = PERM && !P16K; static constexpr int gb = 1024 * 8, sgn = 256; };
template <> struct Fmt<F_IQ2_XS>  { static constexpr int bpb = 74;  static constexpr bool p16 = true,  mn = false, perm = PERM && !P16K; static constexpr int gb = 512 * 8,  sgn = 128; };
template <> struct Fmt<F_IQ2_XXS> { static constexpr int bpb = 66;  static constexpr bool p16 = false, mn = false, perm = PERM; static constexpr int gb = 256 * 8,  sgn = 128; };
template <> struct Fmt<F_Q4_K>    { static constexpr int bpb = 144; static constexpr bool p16 = false, mn = true,  perm = PERM; static constexpr int gb = 0, sgn = 0; };
template <> struct Fmt<F_Q5_K>    { static constexpr int bpb = 176; static constexpr bool p16 = false, mn = true,  perm = PERM; static constexpr int gb = 0, sgn = 0; };
template <> struct Fmt<F_IQ4_XS>  { static constexpr int bpb = 136; static constexpr bool p16 = false, mn = false, perm = false; static constexpr int gb = 0, sgn = 0; };
#ifndef RSF
#define RSF 1
#endif
__host__ __device__ constexpr int rs_of(int ch) { return (RSF && ((ch + 1) & 1) == 0 ? ch + 2 : ch + 1) * 16; }
template <int F> __host__ __device__ constexpr int tab_bytes() { return CBS ? (Fmt<F>::gb + (SGT ? Fmt<F>::sgn * 16 : 0)) : 0; }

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
#if CBS
    const uint4 S = sgt[sbyte];
    v0 = (int) ((g0 ^ S.x) + S.z);
    v1 = (int) ((g1 ^ S.y) + S.w);
#else
    v0 = sgn4(g0, sbyte & 15);
    v1 = sgn4(g1, sbyte >> 4);
#endif
}

struct Tab { const uint32_t* g32; const uint2* g64; const uint4* sg; uint32_t kv[4]; };
// Je Zeile und Superblock einmal geladen (PRE=1): Skala d (dmin), dazu bis zu 4 Woerter (hohe Bits, Skalen je 32)
struct Pre { float d, dm; uint32_t w0, w1, w2, w3; };
#ifndef PRE
#define PRE 1
#endif
#ifndef SGT
#define SGT 1         // 1: Vorzeichenmasken aus der Tabelle (LDS.128), 0: gerechnet (ALU)
#endif
#ifndef KSP
#define KSP 1
#endif
__device__ __forceinline__ uint32_t ksg(uint32_t i) {
#if KSP
    return i | ((__popc(i) & 1) << 7);
#else
    return ksigns_iq2xs[i];
#endif
}
__device__ __forceinline__ uint32_t byte8(uint32_t w0, uint32_t w1, int ib) { return ((ib < 4 ? w0 : w1) >> (8 * (ib & 3))) & 0xFF; }
__device__ __forceinline__ void sgn8t(uint32_t g0, uint32_t g1, uint32_t s8, const uint4* sgt, int& v0, int& v1) {
#if CBS && SGT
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

// Entpacken (PERM=1): Lane t haelt Werte 8t..8t+7 des 32er-Blocks ib: v0 -> MMA-Plaetze 4t..4t+3, v1 -> 16+4t..16+4t+3.
// s0/s1: Skala (bei p16 s0 fuer Werte 0..15, s1 fuer 16..31), mn: Minimum (K-Quants)
template <int F> __device__ __forceinline__ void up(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn);

template <> __device__ __forceinline__ void up<F_IQ3_S>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const uint32_t q = ld16(b + 2 + 8 * ib + 2 * t);
#if PRE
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
#if CBS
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
#if CBS
    const uint32_t g0 = T.g32[q & 0xFF], g1 = T.g32[q >> 8];
#else
    const uint32_t g0 = iq3xxs_grid[q & 0xFF], g1 = iq3xxs_grid[q >> 8];
#endif
#if CBS && SGT
    sgn8t(g0, g1, si, T.sg, v0, v1);
#else
    const uint32_t s8 = ksg(si);
    v0 = sgn4(g0, s8 & 15); v1 = sgn4(g1, s8 >> 4);
#endif
    s0 = s1 = (PRE ? P.d : ldh(b)) * (0.5f + (float) (aux >> 28)) * 0.5f;
    mn = 0.f;
}
template <> __device__ __forceinline__ void up<F_IQ2_XXS>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const uint8_t* p = b + 2 + 8 * ib;
    const uint32_t aux = ld32(p + 4);
    const uint32_t si = (aux >> (7 * t)) & 127;
#if CBS
    const uint2 G = T.g64[p[t]];
#else
    const uint64_t G64 = iq2xxs_grid[p[t]]; const uint2 G = make_uint2((uint32_t) G64, (uint32_t) (G64 >> 32));
#endif
#if CBS && SGT
    sgn8t(G.x, G.y, si, T.sg, v0, v1);
#else
    const uint32_t s8 = ksg(si);
    v0 = sgn4(G.x, s8 & 15); v1 = sgn4(G.y, s8 >> 4);
#endif
    s0 = s1 = (PRE ? P.d : ldh(b)) * (0.5f + (float) (aux >> 28)) * 0.25f;
    mn = 0.f;
}
template <> __device__ __forceinline__ void up<F_IQ2_XS>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const uint32_t w = ld16(b + 2 + 2 * (4 * ib + t));
#if CBS
    const uint2 G = T.g64[w & 511];
#else
    const uint64_t G64 = iq2xs_grid[w & 511]; const uint2 G = make_uint2((uint32_t) G64, (uint32_t) (G64 >> 32));
#endif
#if CBS && SGT
    sgn8t(G.x, G.y, w >> 9, T.sg, v0, v1);
#else
    const uint32_t s8 = ksg(w >> 9);
    v0 = sgn4(G.x, s8 & 15); v1 = sgn4(G.y, s8 >> 4);
#endif
    const uint32_t sc = PRE ? byte8(P.w0, P.w1, ib) : b[66 + ib];
    const float d = PRE ? P.d : ldh(b);
    s0 = d * (0.5f + (float) (sc & 15)) * 0.25f;
    s1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
    mn = 0.f;
}
template <> __device__ __forceinline__ void up<F_IQ2_S>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const uint32_t h = PRE ? byte8(P.w0, P.w1, ib) : b[66 + ib];
    const uint32_t idx = b[2 + 4 * ib + t] | ((h << (8 - 2 * t)) & 0x300);
    const uint32_t s8 = b[2 + 32 + 4 * ib + t];
#if CBS
    const uint2 G = T.g64[idx];
#else
    const uint64_t G64 = iq2s_grid[idx]; const uint2 G = make_uint2((uint32_t) G64, (uint32_t) (G64 >> 32));
#endif
    sgn8t(G.x, G.y, s8, T.sg, v0, v1);
    const uint32_t sc = PRE ? byte8(P.w2, P.w3, ib) : b[74 + ib];
    const float d = PRE ? P.d : ldh(b);
    s0 = d * (0.5f + (float) (sc & 15)) * 0.25f;
    s1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
    mn = 0.f;
}

template <int F> __device__ __forceinline__ void up_nat16(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1) {
    const int e0 = t >> 1, e1 = 2 + (t >> 1), hf = t & 1;
    uint32_t i0, i1, s80, s81, sc;
    if (F == F_IQ2_S) {
        const uint32_t h = PRE ? byte8(P.w0, P.w1, ib) : b[66 + ib];
        i0 = b[2 + 4 * ib + e0] | ((h << (8 - 2 * e0)) & 0x300);
        i1 = b[2 + 4 * ib + e1] | ((h << (8 - 2 * e1)) & 0x300);
        s80 = b[2 + 32 + 4 * ib + e0]; s81 = b[2 + 32 + 4 * ib + e1];
        sc = PRE ? byte8(P.w2, P.w3, ib) : b[74 + ib];
    } else {
        const uint32_t w0 = ld16(b + 2 + 2 * (4 * ib + e0)), w1 = ld16(b + 2 + 2 * (4 * ib + e1));
        i0 = w0 & 511; i1 = w1 & 511; s80 = ksg(w0 >> 9); s81 = ksg(w1 >> 9);
        sc = PRE ? byte8(P.w0, P.w1, ib) : b[66 + ib];
    }
    const uint2 G0 = T.g64[i0], G1 = T.g64[i1];
    v0 = sgn4(hf ? G0.y : G0.x, (s80 >> (4 * hf)) & 15);
    v1 = sgn4(hf ? G1.y : G1.x, (s81 >> (4 * hf)) & 15);
    const float d = PRE ? P.d : ldh(b);
    s0 = d * (0.5f + (float) (sc & 15)) * 0.25f;
    s1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
}
__device__ __forceinline__ void kscale(const uint8_t* q, int j, int& sc, int& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
template <> __device__ __forceinline__ void up<F_Q4_K>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const float d = PRE ? P.d : ldh(b), dmin = PRE ? P.dm : ldh(b + 2);
    int sc, m; kscale(b + 4, ib, sc, m);
    const int sh = 4 * (ib & 1);
    const uint2 q = ld64(b + 16 + 32 * (ib >> 1) + 8 * t);
    v0 = (int) ((q.x >> sh) & 0x0F0F0F0F);
    v1 = (int) ((q.y >> sh) & 0x0F0F0F0F);
    s0 = s1 = d * (float) sc;
    mn = dmin * (float) m;
}
template <> __device__ __forceinline__ void up<F_Q5_K>(const uint8_t* b, int ib, int t, const Tab& T, const Pre& P, int& v0, int& v1, float& s0, float& s1, float& mn) {
    const float d = PRE ? P.d : ldh(b), dmin = PRE ? P.dm : ldh(b + 2);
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
#if PRE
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
    if (!CBS || Fmt<F>::gb == 0) return;
    const uint32_t* src;
    if (F == F_IQ3_S) src = (const uint32_t*) iq3s_grid;
    else if (F == F_IQ3_XXS) src = (const uint32_t*) iq3xxs_grid;
    else if (F == F_IQ2_XXS) src = (const uint32_t*) iq2xxs_grid;
    else if (F == F_IQ2_XS) src = (const uint32_t*) iq2xs_grid;
    else src = (const uint32_t*) iq2s_grid;
    for (int i = threadIdx.x; i < Fmt<F>::gb / 4; i += blockDim.x) ((uint32_t*) smt)[i] = src[i];
    uint4* sg = (uint4*) (smt + Fmt<F>::gb);
    for (int i = threadIdx.x; i < (SGT ? Fmt<F>::sgn : 0); i += blockDim.x) {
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

#if !PW
// Arbeitsstueck: {Experte, Zeilenblock (WPB*16*MT), erste Token-Kachel (8), Kacheln (<= NTM)}
template <int F>
__global__ __launch_bounds__(WPB * 32, MINB) void grouped_iq(const uint8_t* __restrict__ W, int row_bytes, int N, int K, const int4* __restrict__ items,
                                                  int n_items, const uint2* __restrict__ X, const float2* __restrict__ DX2,
                                                  const float2* __restrict__ SX2, float* __restrict__ Y) {
    constexpr int BPB = Fmt<F>::bpb, CH = (BPB + 29) / 16, RS = rs_of(CH), TB = tab_bytes<F>(), NTH = WPB * 32;
    extern __shared__ __align__(16) uint8_t sm[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    lade_tab<F>(sm);
    Tab T;
    T.g32 = (const uint32_t*) sm; T.g64 = (const uint2*) sm; T.sg = (const uint4*) (sm + Fmt<F>::gb);
#pragma unroll
    for (int i = 0; i < 4; ++i) T.kv[i] = F == F_IQ4_XS ? ((const uint32_t*) kvalues_iq4nl)[i] : 0u;
    uint8_t* const wsm = sm + TB;
    const int KB = K / 256, KS = K / 32;
    uint8_t* buf = wsm + warp * ST * (16 * MT) * RS;
    constexpr int XT = NTM * 8 * 32;
    uint2* xs = (uint2*) (wsm + WPB * ST * (16 * MT) * RS);
    float2* dxs = (float2*) (xs + ST * XT);
    float2* sxs = dxs + ST * NTM * 32;
    if (TB) __syncthreads();
#if EPI
    constexpr int CI = 0x4B400000;
    constexpr float CF = 12582912.f;
#else
    constexpr int CI = 0;
    constexpr float CF = 0.f;
#endif
    // Laden eines Superblocks j eines Arbeitsstuecks in Stufe s: Gewichte je Warp, Aktivierungen je Block
    auto stage_all = [&](const int4 itx, int j, int s) {
        const int r0x = itx.y * (WPB * 16 * MT) + warp * (16 * MT);
        const size_t rbx = ((size_t) itx.x * N + r0x) * (size_t) row_bytes;
        uint8_t* dst = buf + s * (16 * MT) * RS;
        for (int idx = lane; idx < (16 * MT) * CH; idx += 32) {
            const int r = idx / CH, c = idx - r * CH;
            const size_t off = rbx + (size_t) r * row_bytes + (size_t) j * BPB;
            cp16(dst + r * RS + c * 16, W + (off & ~(size_t) 15) + c * 16);
        }
        const int tl0 = itx.z, nt = itx.w;
        for (int c = threadIdx.x; c < nt * 128; c += NTH) {
            const int n = c >> 7, w = c & 127;
            cp16((uint8_t*) (xs + s * XT + n * 256) + w * 16, (const uint8_t*) (X + ((size_t) (tl0 + n) * KS + j * 8) * 32) + w * 16);
        }
        for (int c = threadIdx.x; c < nt * 16; c += NTH) {
            const int n = c >> 4, w = c & 15;
            cp16((uint8_t*) (dxs + s * NTM * 32 + n * 32) + w * 16, (const uint8_t*) (DX2 + ((size_t) (tl0 + n) * KS + j * 8) * 4) + w * 16);
            if (Fmt<F>::mn)
                cp16((uint8_t*) (sxs + s * NTM * 32 + n * 32) + w * 16, (const uint8_t*) (SX2 + ((size_t) (tl0 + n) * KS + j * 8) * 4) + w * 16);
        }
    };
    // L2-Vorabruf eines Superblocks: je Gewichtszeile Anfang und Ende, Aktivierungen je Kachel 2 KB
    auto pf_all = [&](const int4 itx, int j) {
        const int r0x = itx.y * (WPB * 16 * MT) + warp * (16 * MT);
        const size_t rbx = ((size_t) itx.x * N + r0x) * (size_t) row_bytes;
        for (int idx = lane; idx < (16 * MT) * 2; idx += 32) {
            const size_t off = rbx + (size_t) (idx >> 1) * row_bytes + (size_t) j * BPB + (idx & 1) * (BPB - 1);
            asm volatile("prefetch.global.L2 [%0];" ::"l"(W + off));
        }
        for (int c = threadIdx.x; c < itx.w * 16; c += NTH) {
            const int n = c >> 4, w = c & 15;
            asm volatile("prefetch.global.L2 [%0];" ::"l"((const uint8_t*) (X + ((size_t) (itx.z + n) * KS + j * 8) * 32) + w * 128));
        }
    };
    const int GS = PERS ? gridDim.x : n_items;
    int sidx = 0;
    int4 itc = blockIdx.x < n_items ? items[blockIdx.x] : make_int4(0, 0, 0, 0);
    if (ST == 2 && blockIdx.x < n_items) { stage_all(itc, 0, 0); cp_commit(); }
    for (int bi = blockIdx.x; bi < n_items; bi += GS) {
        const int4 it = itc;
        const int e = it.x, r0 = it.y * (WPB * 16 * MT) + warp * (16 * MT), tile0 = it.z, ntl = it.w;
        const size_t rowbase = ((size_t) e * N + r0) * (size_t) row_bytes;
        const bool hat_naechstes = bi + GS < n_items;
        const int4 itn = hat_naechstes ? items[bi + GS] : it;
        float acc[MT][NTM][4];
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int n = 0; n < NTM; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.f;

        for (int j = 0; j < KB; ++j) {
            const int s = ST == 2 ? sidx : 0;
            if (ST == 2) {   // naechsten Superblock vorab laden, auch ueber die Grenze des Arbeitsstuecks (XP)
                if (j + 1 < KB) stage_all(it, j + 1, sidx ^ 1);
                else if (hat_naechstes) stage_all(itn, 0, sidx ^ 1);
                cp_commit();
                cp_wait1();
            } else {
                stage_all(it, j, 0);
                cp_commit();
                if (PF) {
                    if (j + 1 < KB) pf_all(it, j + 1);
                    else if (hat_naechstes) pf_all(itn, 0);
                }
                cp_wait0();
            }
            __syncthreads();
            const uint8_t* sb = buf + s * (16 * MT) * RS;
            const uint8_t* pr[2 * MT];
#pragma unroll
            for (int i = 0; i < 2 * MT; ++i) {
                const int row = g + 8 * i;
                pr[i] = sb + row * RS + (int) ((rowbase + (size_t) row * row_bytes + (size_t) j * BPB) & 15);
            }
            Pre P[2 * MT];
#pragma unroll
            for (int i = 0; i < 2 * MT; ++i) P[i] = pre<F>(pr[i]);
            const uint2* xss = xs + s * XT;
            const float2* dxss = dxs + s * NTM * 32;
            const float2* sxss = sxs + s * NTM * 32;
            auto body = [&](auto NTc) {
                constexpr int NT = decltype(NTc)::value;
#pragma unroll kUIB
                for (int ib = 0; ib < 8; ++ib) {
                    int v0[2 * MT], v1[2 * MT]; float s0[2 * MT], s1[2 * MT], mn[2 * MT];
#pragma unroll
                    for (int i = 0; i < 2 * MT; ++i) {
                        if (P16K && Fmt<F>::p16) { up_nat16<F>(pr[i], ib, t, T, P[i], v0[i], v1[i], s0[i], s1[i]); mn[i] = 0.f; }
                        else up<F>(pr[i], ib, t, T, P[i], v0[i], v1[i], s0[i], s1[i], mn[i]);
                    }
                    int a0[2 * MT], a1[2 * MT], b0[2 * MT], b1[2 * MT];
                    if (Fmt<F>::p16 && !P16K) {
#pragma unroll
                        for (int i = 0; i < 2 * MT; ++i) {
                            a0[i] = t < 2 ? v0[i] : 0; a1[i] = t < 2 ? v1[i] : 0;
                            b0[i] = t < 2 ? 0 : v0[i]; b1[i] = t < 2 ? 0 : v1[i];
                        }
                    }
#pragma unroll
                    for (int n0 = 0; n0 < NT; n0 += NG) {   // Gruppen zu NG Kacheln: erst alle MMA, dann der Epilog
                        constexpr int G2 = NG;
                        uint2 xb[G2]; float2 dx[G2], sx[G2];
                        int d1[G2][MT][4], d2[G2][MT][4];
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
                            for (int m = 0; m < MT; ++m) {
                                if (n0 + q < NT) {
                                    const int A = 2 * m, B = 2 * m + 1;
                                    if (Fmt<F>::p16 && P16K) {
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
                            for (int m = 0; m < MT; ++m) {
                                const int n = n0 + q;
                                if (n < NT) {
                                    const int A = 2 * m, B = 2 * m + 1;
                                    const float sc[4] = {s0[A] * dx[q].x, s0[A] * dx[q].y, s0[B] * dx[q].x, s0[B] * dx[q].y};
#pragma unroll
                                    for (int i = 0; i < 4; ++i) {
#if EPI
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
#if EPI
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
            disp<NTM>(ntl, body);
            __syncthreads();
            sidx ^= 1;
        }
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int n = 0; n < NTM; ++n) {
                if (n < ntl) {
                    const int row = r0 + m * 16 + g;
                    const size_t col = (size_t) (tile0 + n) * 8 + 2 * t;
                    Y[col * N + row] = acc[m][n][0];
                    Y[(col + 1) * N + row] = acc[m][n][1];
                    Y[col * N + row + 8] = acc[m][n][2];
                    Y[(col + 1) * N + row + 8] = acc[m][n][3];
                }
            }
        itc = itn;
    }
}

#else
// ---- PW=1: eigener Lade-Warp (Warp WPB) mit NS Stufen und mbarrier (cp.async.mbarrier.arrive), Rechen-Warps ohne eigenes Laden
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint64_t* b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sa(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_wait(uint64_t* b, int par) {
    uint32_t ok = 0;
    while (!ok) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(sa(b)), "r"(par) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t* b) { asm volatile("{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [%0]; }" ::"r"(sa(b)) : "memory"); }
__device__ __forceinline__ void mb_cp_arrive(uint64_t* b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(sa(b)) : "memory"); }

template <int F>
__global__ __launch_bounds__((WPB + 1) * 32, 1) void grouped_iq(const uint8_t* __restrict__ W, int row_bytes, int N, int K, const int4* __restrict__ items,
                                                  int n_items, const uint2* __restrict__ X, const float2* __restrict__ DX2,
                                                  const float2* __restrict__ SX2, float* __restrict__ Y) {
    constexpr int BPB = Fmt<F>::bpb, CH = (BPB + 29) / 16, RS = rs_of(CH), TB = tab_bytes<F>();
    constexpr int XT = NTM * 8 * 32;
    constexpr int WSZ = WPB * 16 * MT * RS, XSZ = XT * 8, DSZ = NTM * 32 * 8;
    constexpr int SSZ = WSZ + XSZ + DSZ * (Fmt<F>::mn ? 2 : 1);   // Bytes je Stufe
    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ __align__(8) uint64_t full[NS], leer[NS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    lade_tab<F>(sm);
    Tab T;
    T.g32 = (const uint32_t*) sm; T.g64 = (const uint2*) sm; T.sg = (const uint4*) (sm + Fmt<F>::gb);
#pragma unroll
    for (int i = 0; i < 4; ++i) T.kv[i] = F == F_IQ4_XS ? ((const uint32_t*) kvalues_iq4nl)[i] : 0u;
    uint8_t* const st0 = sm + TB;
    if (threadIdx.x == 0)
        for (int s = 0; s < NS; ++s) { mb_init(&full[s], 32); mb_init(&leer[s], WPB); }
    __syncthreads();
    const int KB = K / 256, KS = K / 32;
#if EPI
    constexpr int CI = 0x4B400000;
    constexpr float CF = 12582912.f;
#else
    constexpr int CI = 0;
    constexpr float CF = 0.f;
#endif
    if (warp == WPB) {   // Lade-Warp
        int k = 0;
        for (int bi = blockIdx.x; bi < n_items; bi += gridDim.x) {
            const int4 it = items[bi];
            const size_t rb = ((size_t) it.x * N + (size_t) it.y * (WPB * 16 * MT)) * (size_t) row_bytes;
            for (int j = 0; j < KB; ++j, ++k) {
                const int s = k % NS;
                if (k >= NS) mb_wait(&leer[s], ((k / NS) - 1) & 1);
                uint8_t* stw = st0 + s * SSZ;
                uint2* xs = (uint2*) (stw + WSZ);
                float2* dxs = (float2*) (stw + WSZ + XSZ);
                float2* sxs = (float2*) (stw + WSZ + XSZ + DSZ);
                for (int idx = lane; idx < WPB * 16 * MT * CH; idx += 32) {
                    const int r = idx / CH, c = idx - r * CH;
                    const size_t off = rb + (size_t) r * row_bytes + (size_t) j * BPB;
                    cp16(stw + r * RS + c * 16, W + (off & ~(size_t) 15) + c * 16);
                }
                for (int c = lane; c < it.w * 128; c += 32) {
                    const int n = c >> 7, w = c & 127;
                    cp16((uint8_t*) (xs + n * 256) + w * 16, (const uint8_t*) (X + ((size_t) (it.z + n) * KS + j * 8) * 32) + w * 16);
                }
                for (int c = lane; c < it.w * 16; c += 32) {
                    const int n = c >> 4, w = c & 15;
                    cp16((uint8_t*) (dxs + n * 32) + w * 16, (const uint8_t*) (DX2 + ((size_t) (it.z + n) * KS + j * 8) * 4) + w * 16);
                    if (Fmt<F>::mn) cp16((uint8_t*) (sxs + n * 32) + w * 16, (const uint8_t*) (SX2 + ((size_t) (it.z + n) * KS + j * 8) * 4) + w * 16);
                }
                mb_cp_arrive(&full[s]);
            }
        }
        return;
    }
    int k = 0;
    for (int bi = blockIdx.x; bi < n_items; bi += gridDim.x) {
        const int4 it = items[bi];
        const int e = it.x, r0 = it.y * (WPB * 16 * MT) + warp * (16 * MT), tile0 = it.z, ntl = it.w;
        const size_t rowbase = ((size_t) e * N + r0) * (size_t) row_bytes;
        float acc[MT][NTM][4];
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int n = 0; n < NTM; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.f;
        for (int j = 0; j < KB; ++j, ++k) {
            const int s = k % NS;
            mb_wait(&full[s], (k / NS) & 1);
            uint8_t* stw = st0 + s * SSZ;
            const uint8_t* sb = stw + warp * (16 * MT) * RS;
            const uint8_t* pr[2 * MT];
#pragma unroll
            for (int i = 0; i < 2 * MT; ++i) {
                const int row = g + 8 * i;
                pr[i] = sb + row * RS + (int) ((rowbase + (size_t) row * row_bytes + (size_t) j * BPB) & 15);
            }
            Pre P[2 * MT];
#pragma unroll
            for (int i = 0; i < 2 * MT; ++i) P[i] = pre<F>(pr[i]);
            const uint2* xss = (const uint2*) (stw + WSZ);
            const float2* dxss = (const float2*) (stw + WSZ + XSZ);
            const float2* sxss = (const float2*) (stw + WSZ + XSZ + DSZ);
            auto body = [&](auto NTc) {
                constexpr int NT = decltype(NTc)::value;
#pragma unroll kUIB
                for (int ib = 0; ib < 8; ++ib) {
                    int v0[2 * MT], v1[2 * MT]; float s0[2 * MT], s1[2 * MT], mn[2 * MT];
#pragma unroll
                    for (int i = 0; i < 2 * MT; ++i) {
                        if (P16K && Fmt<F>::p16) { up_nat16<F>(pr[i], ib, t, T, P[i], v0[i], v1[i], s0[i], s1[i]); mn[i] = 0.f; }
                        else up<F>(pr[i], ib, t, T, P[i], v0[i], v1[i], s0[i], s1[i], mn[i]);
                    }
                    int a0[2 * MT], a1[2 * MT], b0[2 * MT], b1[2 * MT];
                    if (Fmt<F>::p16 && !P16K) {
#pragma unroll
                        for (int i = 0; i < 2 * MT; ++i) {
                            a0[i] = t < 2 ? v0[i] : 0; a1[i] = t < 2 ? v1[i] : 0;
                            b0[i] = t < 2 ? 0 : v0[i]; b1[i] = t < 2 ? 0 : v1[i];
                        }
                    }
#pragma unroll
                    for (int n0 = 0; n0 < NT; n0 += NG) {   // Gruppen zu NG Kacheln: erst alle MMA, dann der Epilog
                        constexpr int G2 = NG;
                        uint2 xb[G2]; float2 dx[G2], sx[G2];
                        int d1[G2][MT][4], d2[G2][MT][4];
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
                            for (int m = 0; m < MT; ++m) {
                                if (n0 + q < NT) {
                                    const int A = 2 * m, B = 2 * m + 1;
                                    if (Fmt<F>::p16 && P16K) {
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
                            for (int m = 0; m < MT; ++m) {
                                const int n = n0 + q;
                                if (n < NT) {
                                    const int A = 2 * m, B = 2 * m + 1;
                                    const float sc[4] = {s0[A] * dx[q].x, s0[A] * dx[q].y, s0[B] * dx[q].x, s0[B] * dx[q].y};
#pragma unroll
                                    for (int i = 0; i < 4; ++i) {
#if EPI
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
#if EPI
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
            disp<NTM>(ntl, body);
            __syncwarp();
            if (lane == 0) mb_arrive(&leer[s]);
        }
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int n = 0; n < NTM; ++n) {
                if (n < ntl) {
                    const int row = r0 + m * 16 + g;
                    const size_t col = (size_t) (tile0 + n) * 8 + 2 * t;
                    Y[col * N + row] = acc[m][n][0];
                    Y[(col + 1) * N + row] = acc[m][n][1];
                    Y[col * N + row + 8] = acc[m][n][2];
                    Y[(col + 1) * N + row + 8] = acc[m][n][3];
                }
            }
    }
}
#endif

// ---------------------------------------------------------------- Host
struct Tensor { std::vector<uint8_t> bytes; ggml_type type; int64_t K, N, E; size_t row_bytes; };

static Tensor lade(const char* datei, const char* name) {
    ggml_context* meta = nullptr;
    gguf_init_params p = {true, &meta};
    gguf_context* g = gguf_init_from_file(datei, p);
    if (!g) { printf("gguf %s nicht lesbar\n", datei); exit(1); }
    const int64_t id = gguf_find_tensor(g, name);
    if (id < 0) { printf("%s fehlt in %s\n", name, datei); exit(1); }
    ggml_tensor* t = ggml_get_tensor(meta, name);
    Tensor T;
    T.type = t->type; T.K = t->ne[0]; T.N = t->ne[1]; T.E = t->ne[2];
    T.row_bytes = ggml_row_size(t->type, T.K);
    const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id), n = ggml_nbytes(t);
    T.bytes.resize(n);
    const int fd = open(datei, O_RDONLY);
    size_t got = 0;
    while (got < n) { const ssize_t r = pread(fd, T.bytes.data() + got, n - got, off + got); if (r <= 0) { printf("pread\n"); exit(1); } got += r; }
    close(fd);
    gguf_free(g); ggml_free(meta);
    return T;
}

// Router-Datei: {il, n_tok, n_used, ids}; liefert die ids der Schicht L im Ubatch uidx; cat > 1 haengt cat Ubatches ab uidx*cat aneinander
static std::vector<int32_t> router(const char* datei, int L, int uidx, int cat, int& n_tok, int& n_used) {
    FILE* f = fopen(datei, "rb");
    if (!f) { printf("Router-Datei fehlt\n"); exit(1); }
    std::vector<int32_t> out;
    int u = 0, got = 0;
    int32_t h[3];
    n_tok = 0;
    while (fread(h, 4, 3, f) == 3) {
        std::vector<int32_t> ids((size_t) h[1] * h[2]);
        if (fread(ids.data(), 4, ids.size(), f) != ids.size()) break;
        if (h[0] != L) continue;
        if (u >= uidx * cat && u < (uidx + 1) * cat) { out.insert(out.end(), ids.begin(), ids.end()); n_tok += h[1]; n_used = h[2]; ++got; }
        ++u;
    }
    fclose(f);
    if (got != cat) out.clear();
    return out;
}

static double jetzt() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <int F>
static void fall(const char* name, const Tensor& T, const std::vector<int32_t>& ids, int n_tok, int n_used, ggml_backend_t be, int sms) {
    const int K = (int) T.K, N = (int) T.N, E = (int) T.E, KS = K / 32;
    const size_t nb = (size_t) n_tok * n_used;
    std::vector<float> act(nb * K);
    uint64_t s = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (double) (s >> 11) * (1.0 / 9007199254740992.0); };
    for (size_t i = 0; i < act.size(); i += 2) {
        const double u1 = std::max(rnd(), 1e-12), u2 = rnd(), r = sqrt(-2 * log(u1));
        act[i] = (float) (r * cos(2 * M_PI * u2)); if (i + 1 < act.size()) act[i + 1] = (float) (r * sin(2 * M_PI * u2));
    }
    std::vector<int> cnt(E, 0);
    for (int v : ids) cnt[v]++;
    std::vector<std::vector<int>> slots(E);
    for (int tok = 0; tok < n_tok; ++tok) for (int sl = 0; sl < n_used; ++sl) slots[ids[(size_t) tok * n_used + sl]].push_back(tok * n_used + sl);
    std::vector<int> toff(E, 0);
    int tiles = 0, aktiv = 0, maxc = 0;
    for (int e = 0; e < E; ++e) { toff[e] = tiles; tiles += (cnt[e] + 7) / 8; aktiv += cnt[e] > 0; maxc = std::max(maxc, cnt[e]); }
    std::vector<uint2> hX((size_t) tiles * KS * 32, make_uint2(0, 0));
    std::vector<float2> hDX((size_t) tiles * KS * 4, make_float2(0, 0)), hSX((size_t) tiles * KS * 4, make_float2(0, 0));
    std::vector<int8_t> q(K); std::vector<float> dq(KS), sq(KS);
    const bool perm = Fmt<F>::perm;
    for (int e = 0; e < E; ++e)
        for (size_t i = 0; i < slots[e].size(); ++i) {
            const int b = slots[e][i];
            const int tile = toff[e] + (int) i / 8, c = (int) i % 8;
            const float* x = act.data() + (size_t) b * K;
            for (int ks = 0; ks < KS; ++ks) {
                float am = 0; for (int k = 0; k < 32; ++k) am = std::max(am, fabsf(x[ks * 32 + k]));
                const float d = am / 127.f, id = d > 0 ? 1.f / d : 0.f;
                int sum = 0;
                for (int k = 0; k < 32; ++k) { q[ks * 32 + k] = (int8_t) roundf(x[ks * 32 + k] * id); sum += q[ks * 32 + k]; }
                dq[ks] = d; sq[ks] = d * sum;
            }
            for (int ks = 0; ks < KS; ++ks) {
                for (int t = 0; t < 4; ++t) {
                    uint32_t lo, hi;
                    if (perm) { memcpy(&lo, &q[ks * 32 + 8 * t], 4); memcpy(&hi, &q[ks * 32 + 8 * t + 4], 4); }
                    else { memcpy(&lo, &q[ks * 32 + 4 * t], 4); memcpy(&hi, &q[ks * 32 + 16 + 4 * t], 4); }
                    hX[((size_t) tile * KS + ks) * 32 + c * 4 + t] = make_uint2(lo, hi);
                }
                float2& D = hDX[((size_t) tile * KS + ks) * 4 + c / 2];
                float2& S = hSX[((size_t) tile * KS + ks) * 4 + c / 2];
                if (c & 1) { D.y = dq[ks]; S.y = sq[ks]; } else { D.x = dq[ks]; S.x = sq[ks]; }
            }
        }
    // Arbeitsliste, LPT (meiste Kacheln zuerst)
    std::vector<int4> items;
    for (int e = 0; e < E; ++e) {
        const int nt = (cnt[e] + 7) / 8;
        for (int c0 = 0; c0 < nt; c0 += NTM)
            for (int rb = 0; rb < N / (WPB * 16 * MT); ++rb) items.push_back(make_int4(e, rb, toff[e] + c0, std::min(NTM, nt - c0)));
    }
    std::stable_sort(items.begin(), items.end(), [](const int4& a, const int4& b) { return a.w > b.w; });

    uint8_t* dW; uint2* dX; float2 *dDX, *dSX; float* dY; int4* dI; void* flush;
    CK(cudaMalloc(&dW, T.bytes.size() + 256)); CK(cudaMemcpy(dW, T.bytes.data(), T.bytes.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dX, hX.size() * 8)); CK(cudaMemcpy(dX, hX.data(), hX.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dDX, hDX.size() * 8)); CK(cudaMemcpy(dDX, hDX.data(), hDX.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dSX, hSX.size() * 8)); CK(cudaMemcpy(dSX, hSX.data(), hSX.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dY, (size_t) tiles * 8 * N * 4)); CK(cudaMemset(dY, 0, (size_t) tiles * 8 * N * 4));
    CK(cudaMalloc(&dI, items.size() * sizeof(int4))); CK(cudaMemcpy(dI, items.data(), items.size() * sizeof(int4), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&flush, 64 << 20));
    constexpr int CH = (Fmt<F>::bpb + 29) / 16, RS = rs_of(CH);
    const int smem = tab_bytes<F>() + (PW ? NS : ST) * (WPB * 16 * MT * RS + NTM * 8 * 32 * 8 + (Fmt<F>::mn ? 2 : 1) * NTM * 32 * 8);
    constexpr int NTHR = (WPB + PW) * 32;
    CK(cudaFuncSetAttribute(grouped_iq<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    int occ = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, grouped_iq<F>, NTHR, smem));
    const int n_items = (int) items.size();
    long long n_mma = 0;   // Warp-MMA-Anweisungen je Aufruf
    for (const int4& i4 : items) n_mma += (long long) i4.w * MT * WPB * KS * (Fmt<F>::p16 ? 2 : 1);
    const int grid = PERS ? std::min(n_items, sms * occ) : n_items;
    auto launch = [&]() { grouped_iq<F><<<grid, NTHR, smem>>>(dW, (int) T.row_bytes, N, K, dI, n_items, dX, dDX, dSX, dY); };
    for (int i = 0; i < 3; ++i) launch();
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const int reps = 20;
    float tot = 0.f;
    for (int i = 0; i < reps; ++i) {
        CK(cudaMemsetAsync(flush, i, 64 << 20));
        CK(cudaEventRecord(a)); launch(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); tot += ms;
    }
    CK(cudaGetLastError());
    const float ms_neu = tot / reps;

    double ms_mmq = 0;
    std::vector<float> y_mmq;
    const bool mit_mmq = !getenv("P1C_OHNE_MMQ");
    ggml_context* ctx = nullptr; ggml_backend_buffer_t buf = nullptr;
    if (mit_mmq) {
        ggml_init_params ip = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
        ctx = ggml_init(ip);
        ggml_tensor* as = ggml_new_tensor_3d(ctx, T.type, K, N, E);
        ggml_tensor* bt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, n_used, n_tok);
        ggml_tensor* it = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor* out = ggml_mul_mat_id(ctx, as, bt, it);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        ggml_backend_tensor_set(as, T.bytes.data(), 0, T.bytes.size());
        ggml_backend_tensor_set(bt, act.data(), 0, act.size() * 4);
        ggml_backend_tensor_set(it, ids.data(), 0, ids.size() * 4);
        for (int i = 0; i < 3; ++i) ggml_backend_graph_compute(be, gf);
        double tg = 0;
        for (int i = 0; i < reps; ++i) {
            CK(cudaMemset(flush, i, 64 << 20)); CK(cudaDeviceSynchronize());
            const double t0 = jetzt(); ggml_backend_graph_compute(be, gf); tg += jetzt() - t0;
        }
        ms_mmq = tg / reps;
        y_mmq.resize((size_t) N * nb);
        ggml_backend_tensor_get(out, y_mmq.data(), 0, y_mmq.size() * 4);
    }
    std::vector<float> y_neu((size_t) tiles * 8 * N);
    CK(cudaMemcpy(y_neu.data(), dY, y_neu.size() * 4, cudaMemcpyDeviceToHost));

    // Bezug: dequant x FP32, double; Experten: 3 groesste, 3 kleinste aktive; je Experte hoechstens 64 Slots (ub 4096: CPU-Zeit)
    std::vector<int> ord; for (int e = 0; e < E; ++e) if (cnt[e] > 0) ord.push_back(e);
    std::sort(ord.begin(), ord.end(), [&](int x, int y) { return cnt[x] > cnt[y]; });
    std::vector<int> wahl;
    for (int i = 0; i < 3 && i < (int) ord.size(); ++i) wahl.push_back(ord[i]);
    for (int i = 0; i < 3 && (int) ord.size() - 1 - i >= 3; ++i) wahl.push_back(ord[ord.size() - 1 - i]);
    const ggml_type_traits* tr = ggml_get_type_traits(T.type);
    std::vector<float> wd((size_t) N * K);
    double se_n = 0, se_m = 0, sr = 0, mx_n = 0, mx_m = 0, mref = 0;
    for (int e : wahl) {
        tr->to_float(T.bytes.data() + (size_t) e * N * T.row_bytes, wd.data(), (int64_t) N * K);
        for (size_t i = 0; i < slots[e].size() && i < 64; ++i) {
            const int bidx = slots[e][i];
            const size_t col = (size_t) (toff[e] + i / 8) * 8 + i % 8;
            const float* x = act.data() + (size_t) bidx * K;
            for (int r = 0; r < N; ++r) {
                double ref = 0; const float* w = wd.data() + (size_t) r * K;
                for (int k = 0; k < K; ++k) ref += (double) w[k] * x[k];
                const double yn = y_neu[col * N + r];
                const double ym = mit_mmq ? y_mmq[(size_t) bidx * N + r] : ref;
                se_n += (yn - ref) * (yn - ref); se_m += (ym - ref) * (ym - ref); sr += ref * ref;
                mx_n = std::max(mx_n, fabs(yn - ref)); mx_m = std::max(mx_m, fabs(ym - ref)); mref = std::max(mref, fabs(ref));
            }
        }
    }
    const double flop = 2.0 * nb * N * K;
    const double wbytes = (double) aktiv * N * T.row_bytes;
    printf("%-10s %-8s N %4d K %4d ub %4d aktiv %3d max %4d | neu %7.3f ms %6.2f TOPS %5.1f GB/s (%2.0f %%) occ %d grid %d items %d mma %lld | mmq(ggml-Op) %7.3f ms | x%.2f"
           " | NMSE neu %.2e mmq %.2e  max rel neu %.2e mmq %.2e\n",
           name, ggml_type_name(T.type), N, K, n_tok, aktiv, maxc, ms_neu, flop / (ms_neu * 1e9), wbytes / (ms_neu * 1e6), 100 * wbytes / (ms_neu * 1e6) / 288,
           occ, grid, n_items, n_mma, ms_mmq, ms_mmq / ms_neu, se_n / sr, se_m / sr, mx_n / mref, mx_m / mref);
    fflush(stdout);
    if (buf) ggml_backend_buffer_free(buf);
    if (ctx) ggml_free(ctx);
    cudaFree(dW); cudaFree(dX); cudaFree(dDX); cudaFree(dSX); cudaFree(dY); cudaFree(dI); cudaFree(flush);
}

int main(int argc, char** argv) {
    if (argc < 4) { printf("Aufruf: %s ROUTER.bin UB UIDX [FALL]\n", argv[0]); return 2; }
    const char* rb = argv[1];
    const int ub = atoi(argv[2]), uidx = atoi(argv[3]);
    const int cat = getenv("P1C_CAT") ? atoi(getenv("P1C_CAT")) : 1;
    const std::string nur = argc > 4 ? argv[4] : "";
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("Karte %s, %d SMs; Router %s ub %d Ubatch %d cat %d; WPB %d MT %d NTM %d MINB %d ST %d NG %d PF %d PW %d NS %d RSF %d KSP %d P16K %d CBS %d PERM %d EPI %d PERS %d PRE %d SGT %d\n", p.name,
           p.multiProcessorCount, rb, ub, uidx, cat, WPB, MT, NTM, MINB, ST, NG, PF, PW, NS, RSF, KSP, P16K, CBS, PERM, EPI, PERS, PRE, SGT);
    ggml_backend_t be = ggml_backend_cuda_init(0);
    const char* V2D = "Tess-v2-D-00001-of-00002.gguf";
    const char* G23 = "tess-v2-32gb.gguf";
    struct C { const char* fall; const char* datei; int L; const char* rolle; int fmt; };
    const C faelle[] = {
        {"IQ3_S-gu", V2D, 7, "gate", F_IQ3_S},     {"IQ3_S-dn", V2D, 0, "down", F_IQ3_S},
        {"IQ3_XXS-gu", V2D, 13, "gate", F_IQ3_XXS}, {"IQ3_XXS-dn", V2D, 8, "down", F_IQ3_XXS},
        {"IQ2_S-gu", V2D, 3, "gate", F_IQ2_S},     {"IQ2_S-dn", V2D, 3, "down", F_IQ2_S},
        {"IQ2_XS-gu", V2D, 5, "gate", F_IQ2_XS},   {"IQ2_XS-dn", V2D, 2, "down", F_IQ2_XS},
        {"IQ2_XXS-gu", V2D, 0, "gate", F_IQ2_XXS}, {"IQ2_XXS-dn", V2D, 1, "down", F_IQ2_XXS},
        {"Q4_K-gu", G23, 10, "gate", F_Q4_K},
        {"Q5_K-gu", G23, 30, "gate", F_Q5_K},      {"Q5_K-dn", G23, 10, "down", F_Q5_K},
        {"IQ4_XS-gu", G23, 10, "gate", F_IQ4_XS},
    };
    for (const C& c : faelle) {
        if (!nur.empty() && std::string(c.fall).rfind(nur, 0) != 0) continue;   // Praefix: "IQ3_S" trifft IQ3_S-gu/-dn
        char tn[96]; snprintf(tn, sizeof tn, "blk.%d.ffn_%s_exps.weight", c.L, c.rolle);
        Tensor T = lade(c.datei, tn);
        if (c.fmt == F_IQ4_XS) {
            const int64_t nrow = T.N * T.E;
            std::vector<float> f((size_t) nrow * T.K);
            ggml_get_type_traits(T.type)->to_float(T.bytes.data(), f.data(), nrow * T.K);
            std::vector<uint8_t> qb(ggml_row_size(GGML_TYPE_IQ4_XS, T.K) * nrow);
            ggml_quantize_chunk(GGML_TYPE_IQ4_XS, f.data(), qb.data(), 0, nrow, T.K, nullptr);
            T.bytes.swap(qb); T.type = GGML_TYPE_IQ4_XS; T.row_bytes = ggml_row_size(GGML_TYPE_IQ4_XS, T.K);
        }
        int n_tok = 0, n_used = 0;
        std::vector<int32_t> ids = router(rb, c.L, uidx, cat, n_tok, n_used);
        if (ids.empty()) { printf("%s: keine Router-Daten fuer Schicht %d\n", c.fall, c.L); continue; }
        switch (c.fmt) {
            case F_IQ3_S:   fall<F_IQ3_S>(c.fall, T, ids, n_tok, n_used, be, p.multiProcessorCount); break;
            case F_IQ3_XXS: fall<F_IQ3_XXS>(c.fall, T, ids, n_tok, n_used, be, p.multiProcessorCount); break;
            case F_IQ2_S:   fall<F_IQ2_S>(c.fall, T, ids, n_tok, n_used, be, p.multiProcessorCount); break;
            case F_IQ2_XS:  fall<F_IQ2_XS>(c.fall, T, ids, n_tok, n_used, be, p.multiProcessorCount); break;
            case F_IQ2_XXS: fall<F_IQ2_XXS>(c.fall, T, ids, n_tok, n_used, be, p.multiProcessorCount); break;
            case F_Q4_K:    fall<F_Q4_K>(c.fall, T, ids, n_tok, n_used, be, p.multiProcessorCount); break;
            case F_Q5_K:    fall<F_Q5_K>(c.fall, T, ids, n_tok, n_used, be, p.multiProcessorCount); break;
            case F_IQ4_XS:  fall<F_IQ4_XS>(c.fall, T, ids, n_tok, n_used, be, p.multiProcessorCount); break;
        }
    }
    ggml_backend_free(be);
    return 0;
}
