#pragma once
// fle-moe-pf-glu.cuh - FLE_MOE_PF=2 (P1, Bauplan-Schritt 3, 16.12.2026): gate, up und SwiGLU in einem Kern.
// Ein Arbeitsstueck {Experte, Zeilenblock, erste Kachel, Kacheln <= FMG_NTM} rechnet dieselben 32 Zeilen je Warp fuer gate UND up
// gegen dieselbe Aktivierungs-Kachel (einmal geladen), wendet im Epilog SwiGLU an und schreibt das down-Eingangsformat direkt
// (int8 je 32 in der Reihenfolge des down-Formats, d = amax/127, dazu d*sum(q) bei K-Quants), so wie fle_mpf_quant es aus dem
// F32-SwiGLU-Ausgang erzeugt haette. Damit entfallen der F32-Zwischenpuffer, der SwiGLU-Kern und die Requant-Runde fuer down.
// Numerik gleich Schritt 2: dieselbe fmaf-Folge je Element wie grouped_iq (F32-Akkumulator), SwiGLU wie ggml
// (ggml_cuda_op_silu_single(gate) * up), Requant mit denselben Ausdruecken wie fle_mpf_quant. Ziel: bytegleich zu FLE_MOE_PF=1.
// Kachelzahl je Arbeitsstueck 8 statt 16 (zwei Akkumulator-Saetze); die fmaf-Folge je Element haengt davon nicht ab.
// Handgeschrieben (nicht von gen_kern.py erzeugt), benutzt die Bausteine aus fle-moe-pf-kern.cuh.
// Variante SQ (16.12., Q4_K/Q5_K/IQ4_XS): passen zwei Gewichtspuffer (gate + up) nicht in 99 KB Shared Memory (sm_120), laedt der Warp
// gate und up nacheinander in denselben Puffer (je K-Superblock: gate laden, gate rechnen, up laden, up rechnen). Die Aktivierungs-
// Kachel bleibt einmal je Superblock geladen. Die fmaf-Folge je Akkumulator-Element bleibt unveraendert (gate und up haben getrennte
// Akkumulatoren, nur die Reihenfolge der beiden Saetze zueinander aendert sich), also bytegleich zu Schritt 2. Shared Memory [R]:
// Q4_K 108 -> 64 KB, IQ4_XS 106 -> 62 KB, Q5_K 124 -> 72 KB. Die IQ-Formate (<= 92 KB) bleiben bei zwei Puffern.
#include "fle-moe-pf-kern.cuh"
#include "unary.cuh"

namespace fle_mpf {
constexpr int FMG_NTM = 8;
constexpr int FMG_SMEM_MAX = 99 * 1024;   // sm_120 smpbo

template <int F> __host__ __device__ constexpr int fmg_smem(bool sq) {
    return tab_bytes<F>() + FMP_WPB * (sq ? 1 : 2) * (16 * FMP_MT) * rs_of((Fmt<F>::bpb + 29) / 16) + FMG_NTM * 8 * 32 * 8 +
        (Fmt<F>::mn ? 2 : 1) * FMG_NTM * 32 * 8;
}
template <int F> __host__ __device__ constexpr bool fmg_sq() { return fmg_smem<F>(false) > FMG_SMEM_MAX; }
template <int F> __host__ __device__ constexpr int fmg_smem_f() { return fmg_smem<F>(fmg_sq<F>()); }

__device__ __forceinline__ int fmg_pos(int k, bool permo) {   // wie fle_mpf_quant: Platz von Wert k (0..31) im 32-B-Block
    return permo ? k : (k < 16 ? 8 * (k >> 2) + (k & 3) : 8 * ((k - 16) >> 2) + 4 + (k & 3));
}

template <int F>
__global__ __launch_bounds__(FMP_WPB * 32, 1) void grouped_iq_glu(
        const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, int row_bytes, int N, int K,
        const int4* __restrict__ items, const int* __restrict__ n_items_p,
        const uint2* __restrict__ X, const float2* __restrict__ DX2, const float2* __restrict__ SX2,
        const int* __restrict__ colmap, int rowdiv,
        int8_t* __restrict__ Xo, float* __restrict__ DXo, float* __restrict__ SXo, int KSo, int permo, int mno) {
    const int n_items = *n_items_p;
    constexpr int BPB = Fmt<F>::bpb, CH = (BPB + 29) / 16, RS = rs_of(CH), TB = tab_bytes<F>(), NTH = FMP_WPB * 32;
    constexpr int MT = FMP_MT, R = 16 * FMP_MT;
    extern __shared__ __align__(16) uint8_t sm[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    lade_tab<F>(sm);
    Tab T;
    T.g32 = (const uint32_t*) sm; T.g64 = (const uint2*) sm; T.sg = (const uint4*) (sm + Fmt<F>::gb);
#pragma unroll
    for (int i = 0; i < 4; ++i) T.kv[i] = F == F_IQ4_XS ? ((const uint32_t*) kvalues_iq4nl)[i] : 0u;
    uint8_t* const wsm = sm + TB;
    const int KB = K / 256, KS = K / 32;
    constexpr bool SQ = fmg_sq<F>();
    constexpr int NB = SQ ? 1 : 2;   // Gewichtspuffer je Warp
    uint8_t* const bufg = wsm + warp * NB * R * RS;
    uint8_t* const bufu = SQ ? bufg : bufg + R * RS;
    constexpr int XT = FMG_NTM * 8 * 32;
    uint2* xs = (uint2*) (wsm + FMP_WPB * NB * R * RS);
    float2* dxs = (float2*) (xs + XT);
    float2* sxs = dxs + FMG_NTM * 32;
    if (TB) __syncthreads();
#if FMP_EPI
    constexpr int CI = 0x4B400000;
    constexpr float CF = 12582912.f;
#else
    constexpr int CI = 0;
    constexpr float CF = 0.f;
#endif
    // Gewichte der Haelften hs .. hs+nh-1 (0 = gate, 1 = up) dieses Warps laden
    auto stage_w = [&](const int4 itx, int j, int hs, int nh) {
        const int r0x = itx.y * (FMP_WPB * R) + warp * R;
        const size_t rbx = ((size_t) itx.x * N + r0x) * (size_t) row_bytes;
        for (int idx = lane; idx < nh * R * CH; idx += 32) {
            const int hh = idx >= R * CH ? 1 : 0;
            const int h = hs + hh;
            const int id2 = idx - hh * R * CH;
            const int r = id2 / CH, c = id2 - r * CH;
            const size_t off = rbx + (size_t) r * row_bytes + (size_t) j * BPB;
            cp16((h ? bufu : bufg) + r * RS + c * 16, (h ? Wu : Wg) + (off & ~(size_t) 15) + c * 16);
        }
    };
    auto stage_x = [&](const int4 itx, int j) {
        const int tl0 = itx.z, nt = itx.w;
        for (int c = threadIdx.x; c < nt * 128; c += NTH) {
            const int n = c >> 7, w = c & 127, ib = w >> 4, tc = (w >> 1) & 7, hf = w & 1;
            const int sl = colmap[(tl0 + n) * 8 + tc];
            const size_t row = sl < 0 ? 0 : (size_t) (sl / rowdiv);
            cp16((uint8_t*) (xs + n * 256) + w * 16, (const uint8_t*) X + (row * KS + j * 8 + ib) * 32 + hf * 16);
        }
        for (int c = threadIdx.x; c < nt * 64; c += NTH) {
            const int n = c >> 6, ib = (c >> 3) & 7, tc = c & 7;
            const int sl = colmap[(tl0 + n) * 8 + tc];
            const size_t row = sl < 0 ? 0 : (size_t) (sl / rowdiv);
            cp4((float*) (dxs + n * 32) + ib * 8 + tc, (const float*) DX2 + row * KS + j * 8 + ib);
            if (Fmt<F>::mn)
                cp4((float*) (sxs + n * 32) + ib * 8 + tc, (const float*) SX2 + row * KS + j * 8 + ib);
        }
    };
    for (int bi = blockIdx.x; bi < n_items; bi += gridDim.x) {
        const int4 it = items[bi];
        const int e = it.x, r0 = it.y * (FMP_WPB * R) + warp * R, tile0 = it.z, ntl = it.w;
        const size_t rowbase = ((size_t) e * N + r0) * (size_t) row_bytes;
        float acc[2][MT][FMG_NTM][4];   // [0] gate, [1] up
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int n = 0; n < FMG_NTM; ++n)
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[h][m][n][i] = 0.f;

        for (int j = 0; j < KB; ++j) {
            stage_w(it, j, 0, NB);
            stage_x(it, j);
            cp_commit();
            cp_wait0();
            __syncthreads();
          // rechnet die Haelften H0 .. H1-1 gegen die geladene Kachel; je Akkumulator-Element dieselbe fmaf-Folge wie vorher
          auto rechne = [&](auto H0c, auto H1c) {
            constexpr int H0 = decltype(H0c)::value, H1 = decltype(H1c)::value;
            const uint8_t* pr[2][2 * MT];
            Pre P[2][2 * MT];
#pragma unroll
            for (int i = 0; i < 2 * MT; ++i) {
                const int row = g + 8 * i;
                const int o = (int) ((rowbase + (size_t) row * row_bytes + (size_t) j * BPB) & 15);
#pragma unroll
                for (int h = H0; h < H1; ++h) {
                    pr[h][i] = (h ? bufu : bufg) + row * RS + o;
                    P[h][i] = pre<F>(pr[h][i]);
                }
            }
            auto body = [&](auto NTc) {
                constexpr int NT = decltype(NTc)::value;
#pragma unroll kUIB
                for (int ib = 0; ib < 8; ++ib) {
#pragma unroll
                    for (int h = H0; h < H1; ++h) {
                        int v0[2 * MT], v1[2 * MT]; float s0[2 * MT], s1[2 * MT], mn[2 * MT];
#pragma unroll
                        for (int i = 0; i < 2 * MT; ++i) up<F>(pr[h][i], ib, t, T, P[h][i], v0[i], v1[i], s0[i], s1[i], mn[i]);
                        int a0[2 * MT], a1[2 * MT], b0[2 * MT], b1[2 * MT];
                        if (Fmt<F>::p16) {
#pragma unroll
                            for (int i = 0; i < 2 * MT; ++i) {
                                a0[i] = t < 2 ? v0[i] : 0; a1[i] = t < 2 ? v1[i] : 0;
                                b0[i] = t < 2 ? 0 : v0[i]; b1[i] = t < 2 ? 0 : v1[i];
                            }
                        }
#pragma unroll
                        for (int n0 = 0; n0 < NT; n0 += FMP_NG) {
                            constexpr int G2 = FMP_NG;
                            uint2 xb[G2]; float2 dx[G2], sx[G2];
                            int d1[G2][MT][4], d2[G2][MT][4];
#pragma unroll
                            for (int q = 0; q < G2; ++q) {
                                const int n = n0 + q;
                                if (n < NT) {
                                    xb[q] = xs[(n * 8 + ib) * 32 + lane];
                                    dx[q] = dxs[(n * 8 + ib) * 4 + t];
                                    sx[q] = Fmt<F>::mn ? sxs[(n * 8 + ib) * 4 + t] : make_float2(0.f, 0.f);
                                }
                            }
#pragma unroll
                            for (int q = 0; q < G2; ++q)
#pragma unroll
                                for (int m = 0; m < MT; ++m) {
                                    if (n0 + q < NT) {
                                        const int A = 2 * m, B = 2 * m + 1;
                                        if (Fmt<F>::p16) {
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
#if FMP_EPI
                                            const float f = __int_as_float(d1[q][m][i]) - CF;
#else
                                            const float f = (float) d1[q][m][i];
#endif
                                            acc[h][m][n][i] = fmaf(f, sc[i], acc[h][m][n][i]);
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
                                                acc[h][m][n][i] = fmaf(f, sc2[i], acc[h][m][n][i]);
                                            }
                                        }
                                        if (Fmt<F>::mn) {
                                            acc[h][m][n][0] = fmaf(-mn[A], sx[q].x, acc[h][m][n][0]);
                                            acc[h][m][n][1] = fmaf(-mn[A], sx[q].y, acc[h][m][n][1]);
                                            acc[h][m][n][2] = fmaf(-mn[B], sx[q].x, acc[h][m][n][2]);
                                            acc[h][m][n][3] = fmaf(-mn[B], sx[q].y, acc[h][m][n][3]);
                                        }
                                    }
                                }
                        }
                    }
                }
            };
            disp<FMG_NTM>(ntl, body);
          };
            if constexpr (SQ) {
                rechne(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
                __syncwarp();                 // alle Lanes sind mit gate im Puffer fertig
                stage_w(it, j, 1, 1);         // up in denselben Puffer
                cp_commit();
                cp_wait0();
                __syncwarp();                 // up-Zeilen der anderen Lanes sichtbar
                rechne(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
            } else {
                rechne(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
            }
            __syncthreads();
        }
        // Epilog: SwiGLU, dann je Spalte und 32er-Block (die 32 Zeilen dieses Warps) int8 wie fle_mpf_quant
        const int kso = r0 >> 5;
#pragma unroll
        for (int n = 0; n < FMG_NTM; ++n) {
            if (n < ntl) {
                const int col = (tile0 + n) * 8 + 2 * t;
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {   // Spalte col + cc: Akkumulator-Plaetze cc und cc + 2
                    const int sl = colmap[col + cc];
                    float hv[2 * MT];
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        hv[2 * m]     = ggml_cuda_op_silu_single(acc[0][m][n][cc])     * acc[1][m][n][cc];
                        hv[2 * m + 1] = ggml_cuda_op_silu_single(acc[0][m][n][cc + 2]) * acc[1][m][n][cc + 2];
                    }
                    float am = 0.f;
#pragma unroll
                    for (int k = 0; k < 2 * MT; ++k) am = fmaxf(am, fabsf(hv[k]));
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
                    const float d = am / 127.0f;
                    int qs = 0;
                    int qv[2 * MT];
#pragma unroll
                    for (int k = 0; k < 2 * MT; ++k) {
                        qv[k] = am == 0.0f ? 0 : (int) roundf(hv[k] / d);
                        qs += qv[k];
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) qs += __shfl_xor_sync(0xffffffff, qs, o);
                    if (sl >= 0) {
                        const size_t blk = (size_t) sl * KSo + kso;
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            Xo[blk * 32 + fmg_pos(m * 16 + g,     permo)] = (int8_t) qv[2 * m];
                            Xo[blk * 32 + fmg_pos(m * 16 + g + 8, permo)] = (int8_t) qv[2 * m + 1];
                        }
                        if (g == 0) {
                            DXo[blk] = d;
                            if (mno) SXo[blk] = d * (float) qs;
                        }
                    }
                }
            }
        }
    }
}
} // namespace fle_mpf
