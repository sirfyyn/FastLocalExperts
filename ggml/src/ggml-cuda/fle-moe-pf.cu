// fle-moe-pf.cu - FLE_MOE_PF (P1 MoE-Prefill, Bauplan-Schritt 2,
// Messung P1-BENCH-3.md). Ersetzt im Prefill (n_tok >= FLE_MOE_PF_MIN, Vorgabe 64) den mmq-Pfad von MUL_MAT_ID fuer
// IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, Q4_K, Q5_K und IQ4_XS durch drei Kerne:
//   1. fle_mpf_route  (1 Block): Histogramm der ids, Kacheln je Experte (8 Spalten), Spalte je Slot, Arbeitsliste LPT
//                     (absteigend nach Kachelzahl, Zaehlsortierung), colmap Spalte -> Slot. Alles auf der Karte, graph-faehig.
//   2. fle_mpf_quant  (1 Block je Zeile von src1: Token bei gate/up, Slot bei down): Aktivierung je 32 nach int8
//                     (d = amax/127, wie q8_1), 32 B je Block in B-Fragment-Reihenfolge (k-Permutation ausser IQ4_XS),
//                     dazu d und d*sum(q) je 32. Jede Zeile nur einmal (v1 kopierte gate/up je Slot, also 8-fach).
//   3. grouped_iq<F>  (persistent, SMs x Belegung): Endvariante k1 aus benches/fle-p1/moe_iq_mma3.cu, holt die Aktivierungen
//                     je Spalte ueber colmap aus ihrer Zeile und schreibt direkt in dst.
// Gate/up und down laufen getrennt wie im Bench; down-Epilog mit Router-Gewicht ist offen (Bauplan-Schritt 4).
// Numerik: dieselben int8-Werte je 32 wie q8_1, andere Summationsreihenfolge -> Rauschklasse, KLD-Tor statt Bytevergleich.
// Ohne Schalter wird nichts davon aufgerufen (fle_moe_pf_passt liefert false), RC2 bleibt bytegleich.
// Bauplan-Schritt 3 (FLE_MOE_PF=2): fle_moe_pf_glu verschmilzt gate, up und SwiGLU (grouped_iq_glu, fle-moe-pf-glu.cuh) und
// schreibt das down-Eingangsformat direkt in den Speicher des GLU-Knotens; der folgende down-Aufruf erkennt das an
// fle_mpf_vorq und ueberspringt sein Quantisieren. Ziel: bytegleich zu FLE_MOE_PF=1.
#include "fle-moe-pf.cuh"
#include "fle-moe-pf-kern.cuh"
#include "fle-moe-pf-glu.cuh"

#include <algorithm>
#include <cstdlib>

using namespace fle_mpf;

static int fle_moe_pf_stufe() {
    static const int s = [] {
        const char * v = getenv("FLE_MOE_PF");
        return v != nullptr ? std::max(0, atoi(v)) : 0;
    }();
    return s;
}

static bool fle_moe_pf_an() {
    return fle_moe_pf_stufe() != 0;
}

// je Geraet: Datenzeiger des GLU-Knotens, in den fle_moe_pf_glu das down-Eingangsformat schon geschrieben hat
static const void * fle_mpf_vorq[GGML_CUDA_MAX_DEVICES] = {nullptr};

static int fle_moe_pf_min() {
    static const int m = [] {
        const char * v = getenv("FLE_MOE_PF_MIN");
        return v != nullptr ? std::max(1, atoi(v)) : FLE_MOE_PF_MIN_DEF;
    }();
    return m;
}

static int fle_mpf_fmt(ggml_type t) {
    switch (t) {
        case GGML_TYPE_IQ3_S:   return F_IQ3_S;
        case GGML_TYPE_IQ3_XXS: return F_IQ3_XXS;
        case GGML_TYPE_IQ2_S:   return F_IQ2_S;
        case GGML_TYPE_IQ2_XS:  return F_IQ2_XS;
        case GGML_TYPE_IQ2_XXS: return F_IQ2_XXS;
        case GGML_TYPE_Q4_K:    return F_Q4_K;
        case GGML_TYPE_Q5_K:    return F_Q5_K;
        case GGML_TYPE_IQ4_XS:  return F_IQ4_XS;
        default:                return -1;
    }
}

static constexpr int FLE_MPF_ROWS = FMP_WPB * 16 * FMP_MT;   // Gewichtszeilen je Arbeitsstueck (256)
static constexpr int FLE_MPF_ROUTE_THREADS = 1024;
static constexpr int FLE_MPF_MAX_E = 1024;

bool fle_moe_pf_passt(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc) {
    if (!fle_moe_pf_an()) {
        return false;
    }
    if (src0 == nullptr || src1 == nullptr || ids == nullptr || dst == nullptr) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (fle_mpf_fmt(src0->type) < 0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }
    const int64_t K = src0->ne[0], N = src0->ne[1], E = src0->ne[2];
    const int64_t n_used = ids->ne[0], n_tok = ids->ne[1];
    if (K % 256 != 0 || N % FLE_MPF_ROWS != 0 || E > FLE_MPF_MAX_E || src0->ne[3] != 1) {
        return false;
    }
    if (src0->nb[1] != ggml_row_size(src0->type, K) || src0->nb[2] != src0->nb[1] * N || ((uintptr_t) src0->data) % 16 != 0) {
        return false;
    }
    if (src1->ne[0] != K || src1->nb[0] != sizeof(float) || src1->ne[2] != n_tok || src1->ne[3] != 1 ||
        (src1->ne[1] != 1 && src1->ne[1] != n_used)) {
        return false;
    }
    if (dst->ne[0] != N || dst->ne[1] != n_used || dst->ne[2] != n_tok || dst->ne[3] != 1 || dst->nb[0] != sizeof(float) ||
        dst->nb[1] % sizeof(float) != 0 || dst->nb[2] % sizeof(float) != 0) {
        return false;
    }
    if (ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    return n_tok >= fle_moe_pf_min() && n_used * n_tok <= (int64_t) INT32_MAX / 8;
}

// meta[0] = Arbeitsstuecke, meta[1] = Kacheln; NTMX = Kacheln je Arbeitsstueck (16 getrennt, 8 verschmolzen)
template <int NTMX>
static __global__ void __launch_bounds__(FLE_MPF_ROUTE_THREADS) fle_mpf_route(
        const char * __restrict__ ids, size_t ids_nb1, int n_used, int n_tok, int E, int RB,
        int * __restrict__ slotpos, int * __restrict__ colmap, int4 * __restrict__ items, int * __restrict__ meta) {
#undef FMP_NTM
#define FMP_NTM NTMX
    __shared__ int cnt[FLE_MPF_MAX_E];
    __shared__ int toff[FLE_MPF_MAX_E];
    __shared__ int bcnt[FMP_NTM + 1], bbase[FMP_NTM + 1], bfill[FMP_NTM + 1];
    __shared__ int n_tiles_s;
    const int tid = threadIdx.x, nth = blockDim.x;
    const int n_slots = n_used * n_tok;
    for (int e = tid; e < E; e += nth) {
        cnt[e] = 0;
    }
    if (tid <= FMP_NTM) {
        bcnt[tid] = 0;
        bfill[tid] = 0;
    }
    __syncthreads();
    for (int i = tid; i < n_slots; i += nth) {
        const int tok = i / n_used, sl = i - tok * n_used;
        const int e = *(const int *) (ids + (size_t) tok * ids_nb1 + (size_t) sl * sizeof(int));
        slotpos[i] = atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        for (int e = 0; e < E; ++e) {
            toff[e] = s;
            s += (cnt[e] + 7) / 8;
        }
        n_tiles_s = s;
        meta[1] = s;
    }
    for (int e = tid; e < E; e += nth) {
        const int nt = (cnt[e] + 7) / 8;
        const int voll = nt / FMP_NTM, rest = nt % FMP_NTM;
        if (voll) {
            atomicAdd(&bcnt[FMP_NTM], voll * RB);
        }
        if (rest) {
            atomicAdd(&bcnt[rest], RB);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        for (int w = FMP_NTM; w >= 1; --w) {
            bbase[w] = s;
            s += bcnt[w];
        }
        meta[0] = s;
    }
    const int n_tiles = n_tiles_s;
    for (int i = tid; i < n_tiles * 8; i += nth) {
        colmap[i] = -1;
    }
    __syncthreads();
    // Arbeitsliste, LPT: Eimer nach Kachelzahl absteigend; die Reihenfolge innerhalb eines Eimers aendert keine Ausgabe
    for (int e = tid; e < E; e += nth) {
        const int nt = (cnt[e] + 7) / 8;
        for (int c0 = 0; c0 < nt; c0 += FMP_NTM) {
            const int w = min(FMP_NTM, nt - c0);
            const int p = bbase[w] + atomicAdd(&bfill[w], RB);
            for (int rb = 0; rb < RB; ++rb) {
                items[p + rb] = make_int4(e, rb, toff[e] + c0, w);
            }
        }
    }
    for (int i = tid; i < n_slots; i += nth) {
        const int tok = i / n_used, sl = i - tok * n_used;
        const int e = *(const int *) (ids + (size_t) tok * ids_nb1 + (size_t) sl * sizeof(int));
        const int col = toff[e] * 8 + slotpos[i];
        slotpos[i] = col;
        colmap[col] = i;
    }
#undef FMP_NTM
#define FMP_NTM 16
}

// Ein Block je Zeile von src1 (Token bei gate/up mit ne11 = 1, Slot bei down), ein Warp je 32er-Block: int8 wie q8_1
// (d = amax/127), je Block 32 B in der Reihenfolge des B-Fragments (k-Permutation ausser IQ4_XS), dazu d und d*sum(q)
template <bool PERMQ, bool MITSUM>
static __global__ void __launch_bounds__(256) fle_mpf_quant(
        const char * __restrict__ src1, size_t nb11, size_t nb12, int ne11, int K,
        int8_t * __restrict__ X, float * __restrict__ DX, float * __restrict__ SX) {
    const int r = blockIdx.x;
    const int tok = r / ne11, sl = r - tok * ne11;
    const float * x = (const float *) (src1 + (size_t) tok * nb12 + (size_t) sl * nb11);
    const int KS = K / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int pos = PERMQ ? lane : (lane < 16 ? 8 * (lane >> 2) + (lane & 3) : 8 * ((lane - 16) >> 2) + 4 + (lane & 3));
    for (int ks = warp; ks < KS; ks += nw) {
        const float v = x[ks * 32 + lane];
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, o));
        }
        const float d = am / 127.0f;
        const int q = am == 0.0f ? 0 : (int) roundf(v / d);
        const size_t blk = (size_t) r * KS + ks;
        X[blk * 32 + pos] = (int8_t) q;
        if (MITSUM) {
            int s = q;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                s += __shfl_xor_sync(0xffffffff, s, o);
            }
            if (lane == 0) {
                SX[blk] = d * (float) s;
            }
        }
        if (lane == 0) {
            DX[blk] = d;
        }
    }
}

template <int F>
static void fle_mpf_launch(ggml_backend_cuda_context & ctx, const uint8_t * W, int row_bytes, int N, int K, const int4 * items,
        const int * meta, int max_items, const uint2 * X, const float2 * DX, const float2 * SX, float * Y, const int * colmap,
        int n_used, size_t nb1f, size_t nb2f, int rowdiv) {
    constexpr int CH = (Fmt<F>::bpb + 29) / 16, RS = rs_of(CH);
    constexpr int smem = tab_bytes<F>() + FMP_ST * (FMP_WPB * 16 * FMP_MT * RS + FMP_NTM * 8 * 32 * 8 + (Fmt<F>::mn ? 2 : 1) * FMP_NTM * 32 * 8);
    constexpr int nthr = FMP_WPB * 32;
    static int occ[GGML_CUDA_MAX_DEVICES] = {0};
    const int dev = ctx.device;
    if (occ[dev] == 0) {
        CUDA_CHECK(cudaFuncSetAttribute(grouped_iq<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        int o = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, grouped_iq<F>, nthr, smem));
        occ[dev] = std::max(1, o);
    }
    const int nsm  = ggml_cuda_info().devices[dev].nsm;
    const int grid = std::max(1, std::min(max_items, nsm * occ[dev]));
    grouped_iq<F><<<grid, nthr, smem, ctx.stream()>>>(W, row_bytes, N, K, items, meta, X, DX, SX, Y, colmap, n_used, nb1f, nb2f, rowdiv);
    CUDA_CHECK(cudaGetLastError());
}


void fle_moe_pf_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    static bool gemeldet = false;
    if (!gemeldet) {
        gemeldet = true;
        GGML_LOG_WARN("FLE_MOE_PF: eigener MoE-Prefill-Kern an (ab %d Token je Ubatch)\n", fle_moe_pf_min());
    }
    const int F = fle_mpf_fmt(src0->type);
    const int K = (int) src0->ne[0], N = (int) src0->ne[1], E = (int) src0->ne[2];
    const int n_used = (int) ids->ne[0], n_tok = (int) ids->ne[1];
    const int KS = K / 32, RB = N / FLE_MPF_ROWS;
    const int n_slots = n_used * n_tok;
    const int max_tiles = (n_slots + 7) / 8 + E;
    const int max_items = (max_tiles / FMP_NTM + E) * RB;
    const int ne11 = (int) src1->ne[1];          // 1 (gate/up: eine Zeile je Token) oder n_used (down: eine Zeile je Slot)
    const int n_rows = n_tok * ne11;
    const int rowdiv = n_used / ne11;            // Zeile = Slot / rowdiv
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int>    slotpos(ctx.pool(), n_slots);
    ggml_cuda_pool_alloc<int>    colmap(ctx.pool(), (size_t) max_tiles * 8);
    ggml_cuda_pool_alloc<int4>   items(ctx.pool(), max_items);
    ggml_cuda_pool_alloc<int>    meta(ctx.pool(), 2);
    ggml_cuda_pool_alloc<uint2>  X(ctx.pool(), (size_t) n_rows * KS * 4);
    ggml_cuda_pool_alloc<float>  DX(ctx.pool(), (size_t) n_rows * KS);
    const bool mn = F == F_Q4_K || F == F_Q5_K;   // K-Quants brauchen d*sum(q) fuer das Minimum
    ggml_cuda_pool_alloc<float>  SX(ctx.pool(), mn ? (size_t) n_rows * KS : 1);

    fle_mpf_route<FMP_NTM><<<1, FLE_MPF_ROUTE_THREADS, 0, stream>>>((const char *) ids->data, ids->nb[1], n_used, n_tok, E, RB,
        slotpos.get(), colmap.get(), items.get(), meta.get());
    CUDA_CHECK(cudaGetLastError());

    const bool permq = F != F_IQ4_XS;
    int8_t * Xb = (int8_t *) X.get();
    const char * s1 = (const char *) src1->data;
    // Schritt 3: down-Eingang schon von fle_moe_pf_glu im Speicher des GLU-Knotens abgelegt
    const int dev = ctx.device;
    const bool vorq = fle_mpf_vorq[dev] != nullptr;
    if (vorq) {
        if (fle_mpf_vorq[dev] != src1->data || ne11 != n_used) {
            GGML_ABORT("FLE_MOE_PF=2: down-Aufruf passt nicht zum verschmolzenen GLU-Knoten");
        }
        fle_mpf_vorq[dev] = nullptr;
    }
    const uint2 * Xin  = vorq ? (const uint2 *) src1->data : X.get();
    const float * DXin = vorq ? (const float *) ((const int8_t *) src1->data + (size_t) n_rows * KS * 32) : DX.get();
    const float * SXin = vorq ? DXin + (size_t) n_rows * KS : SX.get();
    if (vorq) {
        // nichts zu quantisieren
    } else if (permq && mn) {
        fle_mpf_quant<true, true><<<n_rows, 256, 0, stream>>>(s1, src1->nb[1], src1->nb[2], ne11, K, Xb, DX.get(), SX.get());
    } else if (permq) {
        fle_mpf_quant<true, false><<<n_rows, 256, 0, stream>>>(s1, src1->nb[1], src1->nb[2], ne11, K, Xb, DX.get(), SX.get());
    } else {
        fle_mpf_quant<false, false><<<n_rows, 256, 0, stream>>>(s1, src1->nb[1], src1->nb[2], ne11, K, Xb, DX.get(), SX.get());
    }
    CUDA_CHECK(cudaGetLastError());

    const uint8_t * W = (const uint8_t *) src0->data;
    const int rb = (int) src0->nb[1];
    float * Y = (float *) dst->data;
    const size_t nb1f = dst->nb[1] / sizeof(float), nb2f = dst->nb[2] / sizeof(float);
    const float2 * D2 = (const float2 *) DXin;
    const float2 * S2 = (const float2 *) SXin;
#define FLE_MPF_FALL(FT) case FT: fle_mpf_launch<FT>(ctx, W, rb, N, K, items.get(), meta.get(), max_items, Xin, D2, S2, Y, colmap.get(), \
                                                     n_used, nb1f, nb2f, rowdiv); break
    switch (F) {
        FLE_MPF_FALL(F_IQ3_S);
        FLE_MPF_FALL(F_IQ3_XXS);
        FLE_MPF_FALL(F_IQ2_S);
        FLE_MPF_FALL(F_IQ2_XS);
        FLE_MPF_FALL(F_IQ2_XXS);
        FLE_MPF_FALL(F_Q4_K);
        FLE_MPF_FALL(F_Q5_K);
        FLE_MPF_FALL(F_IQ4_XS);
        default: GGML_ABORT("FLE_MOE_PF: Format");
    }
#undef FLE_MPF_FALL
}

// ---- Bauplan-Schritt 3: gate + up + SwiGLU in einem Kern (FLE_MOE_PF=2) ----

template <int F>
static constexpr int fle_mpf_glu_smem() {
    return fmg_smem_f<F>();   // Q4_K/Q5_K/IQ4_XS: Variante SQ (gate und up nacheinander im selben Puffer), siehe fle-moe-pf-glu.cuh
}

// Shared Memory des verschmolzenen Kerns je Format; seit Variante SQ liegen alle Formate unter 99 KB (sm_120)
static int fle_mpf_glu_smem_of(int F) {
    switch (F) {
        case F_IQ3_S:   return fle_mpf_glu_smem<F_IQ3_S>();
        case F_IQ3_XXS: return fle_mpf_glu_smem<F_IQ3_XXS>();
        case F_IQ2_S:   return fle_mpf_glu_smem<F_IQ2_S>();
        case F_IQ2_XS:  return fle_mpf_glu_smem<F_IQ2_XS>();
        case F_IQ2_XXS: return fle_mpf_glu_smem<F_IQ2_XXS>();
        case F_Q4_K:    return fle_mpf_glu_smem<F_Q4_K>();
        case F_Q5_K:    return fle_mpf_glu_smem<F_Q5_K>();
        case F_IQ4_XS:  return fle_mpf_glu_smem<F_IQ4_XS>();
        default:        return 1 << 30;
    }
}

template <int F>
static void fle_mpf_glu_launch(ggml_backend_cuda_context & ctx, const uint8_t * Wg, const uint8_t * Wu, int row_bytes, int N, int K,
        const int4 * items, const int * meta, int max_items, const uint2 * X, const float2 * DX, const float2 * SX, const int * colmap,
        int rowdiv, int8_t * Xo, float * DXo, float * SXo, int KSo, int permo, int mno) {
    constexpr int smem = fle_mpf_glu_smem<F>();
    constexpr int nthr = FMP_WPB * 32;
    static int occ[GGML_CUDA_MAX_DEVICES] = {0};
    const int dev = ctx.device;
    if (occ[dev] == 0) {
        CUDA_CHECK(cudaFuncSetAttribute(grouped_iq_glu<F>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        int o = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, grouped_iq_glu<F>, nthr, smem));
        occ[dev] = std::max(1, o);
    }
    const int nsm  = ggml_cuda_info().devices[dev].nsm;
    const int grid = std::max(1, std::min(max_items, nsm * occ[dev]));
    grouped_iq_glu<F><<<grid, nthr, smem, ctx.stream()>>>(Wg, Wu, row_bytes, N, K, items, meta, X, DX, SX, colmap, rowdiv,
        Xo, DXo, SXo, KSo, permo, mno);
    CUDA_CHECK(cudaGetLastError());
}

bool fle_moe_pf_glu(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i_glu, const ggml_tensor * gate, const ggml_tensor * up,
        const ggml_tensor * glu) {
    if (fle_moe_pf_stufe() < 2) {
        return false;
    }
    if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
            ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 ||
            glu->src[0] != gate || glu->src[1] != up) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!fle_moe_pf_passt(gate->src[0], gate->src[1], gate->src[2], gate, cc) || !fle_moe_pf_passt(up->src[0], up->src[1], up->src[2], up, cc)) {
        return false;
    }
    const ggml_tensor * wg = gate->src[0];
    const ggml_tensor * wu = up->src[0];
    if (wg->type != wu->type || !ggml_are_same_shape(wg, wu) || wg->nb[1] != wu->nb[1] || gate->src[1] != up->src[1] || gate->src[2] != up->src[2] ||
            gate->src[1]->ne[1] != 1) {
        return false;
    }
    if (glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !ggml_are_same_shape(glu, gate) || (glu->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, i_glu) != 1) {
        return false;
    }
    // der einzige Verbraucher muss der down-MUL_MAT_ID sein, und der muss selbst ueber FLE_MOE_PF laufen
    const ggml_tensor * down = nullptr;
    for (int k = i_glu + 1; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * nd = cgraph->nodes[k];
        if (nd->src[0] == glu || nd->src[1] == glu || nd->src[2] == glu) {
            down = nd;
            break;
        }
    }
    if (down == nullptr || down->op != GGML_OP_MUL_MAT_ID || down->src[1] != glu || !fle_moe_pf_passt(down->src[0], down->src[1], down->src[2], down, cc)) {
        return false;
    }
    const int Fd = fle_mpf_fmt(down->src[0]->type);
    const int F  = fle_mpf_fmt(wg->type);
    if ((size_t) fle_mpf_glu_smem_of(F) > ggml_cuda_info().devices[ctx.device].smpbo) {
        return false;
    }
    static bool gemeldet = false;
    if (!gemeldet) {
        gemeldet = true;
        GGML_LOG_WARN("FLE_MOE_PF=2: gate, up und SwiGLU verschmolzen (Bauplan-Schritt 3)\n");
    }
    static uint32_t fmt_gemeldet = 0;   // einmal je Format: welche Formate verschmolzen laufen (Beleg fuer Q4_K/Q5_K/IQ4_XS)
    if (F >= 0 && F < 32 && !(fmt_gemeldet & (1u << F))) {
        fmt_gemeldet |= 1u << F;
        GGML_LOG_WARN("FLE_MOE_PF=2: verschmolzen fuer %s (Shared Memory %d B)\n", ggml_type_name(wg->type), fle_mpf_glu_smem_of(F));
    }

    const int K = (int) wg->ne[0], N = (int) wg->ne[1], E = (int) wg->ne[2];
    const ggml_tensor * ids = up->src[2];
    const ggml_tensor * src1 = up->src[1];
    const int n_used = (int) ids->ne[0], n_tok = (int) ids->ne[1];
    const int KS = K / 32, RB = N / FLE_MPF_ROWS;
    const int n_slots = n_used * n_tok;
    const int max_tiles = (n_slots + 7) / 8 + E;
    const int max_items = (max_tiles / FMG_NTM + E) * RB;
    const int n_rows = n_tok;                       // gate/up: eine Zeile je Token
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int>    slotpos(ctx.pool(), n_slots);
    ggml_cuda_pool_alloc<int>    colmap(ctx.pool(), (size_t) max_tiles * 8);
    ggml_cuda_pool_alloc<int4>   items(ctx.pool(), max_items);
    ggml_cuda_pool_alloc<int>    meta(ctx.pool(), 2);
    ggml_cuda_pool_alloc<uint2>  X(ctx.pool(), (size_t) n_rows * KS * 4);
    ggml_cuda_pool_alloc<float>  DX(ctx.pool(), (size_t) n_rows * KS);
    const bool mn = F == F_Q4_K || F == F_Q5_K;
    ggml_cuda_pool_alloc<float>  SX(ctx.pool(), mn ? (size_t) n_rows * KS : 1);

    fle_mpf_route<FMG_NTM><<<1, FLE_MPF_ROUTE_THREADS, 0, stream>>>((const char *) ids->data, ids->nb[1], n_used, n_tok, E, RB,
        slotpos.get(), colmap.get(), items.get(), meta.get());
    CUDA_CHECK(cudaGetLastError());

    const bool permq = F != F_IQ4_XS;
    int8_t * Xb = (int8_t *) X.get();
    const char * s1 = (const char *) src1->data;
    if (permq && mn) {
        fle_mpf_quant<true, true><<<n_rows, 256, 0, stream>>>(s1, src1->nb[1], src1->nb[2], 1, K, Xb, DX.get(), SX.get());
    } else if (permq) {
        fle_mpf_quant<true, false><<<n_rows, 256, 0, stream>>>(s1, src1->nb[1], src1->nb[2], 1, K, Xb, DX.get(), SX.get());
    } else {
        fle_mpf_quant<false, false><<<n_rows, 256, 0, stream>>>(s1, src1->nb[1], src1->nb[2], 1, K, Xb, DX.get(), SX.get());
    }
    CUDA_CHECK(cudaGetLastError());

    // Ausgabe: down-Eingang im Speicher des GLU-Knotens (n_slots Zeilen zu N/32 Bloecken: 32 B int8, dann d, dann d*sum(q))
    const int KSo = N / 32;
    int8_t * Xo  = (int8_t *) glu->data;
    float  * DXo = (float *) (Xo + (size_t) n_slots * KSo * 32);
    float  * SXo = DXo + (size_t) n_slots * KSo;
    GGML_ASSERT((size_t) n_slots * KSo * 40 <= ggml_nbytes(glu));
    const int permo = Fd != F_IQ4_XS;
    const int mno   = Fd == F_Q4_K || Fd == F_Q5_K;

    const uint8_t * Wg = (const uint8_t *) wg->data;
    const uint8_t * Wu = (const uint8_t *) wu->data;
    const int rb = (int) wg->nb[1];
    const float2 * D2 = (const float2 *) DX.get();
    const float2 * S2 = (const float2 *) SX.get();
#define FLE_MPF_GFALL(FT) case FT: fle_mpf_glu_launch<FT>(ctx, Wg, Wu, rb, N, K, items.get(), meta.get(), max_items, X.get(), D2, S2, \
                                                          colmap.get(), n_used, Xo, DXo, SXo, KSo, permo, mno); break
    switch (F) {
        FLE_MPF_GFALL(F_IQ3_S);
        FLE_MPF_GFALL(F_IQ3_XXS);
        FLE_MPF_GFALL(F_IQ2_S);
        FLE_MPF_GFALL(F_IQ2_XS);
        FLE_MPF_GFALL(F_IQ2_XXS);
        FLE_MPF_GFALL(F_Q4_K);
        FLE_MPF_GFALL(F_Q5_K);
        FLE_MPF_GFALL(F_IQ4_XS);
        default: GGML_ABORT("FLE_MOE_PF=2: Format");
    }
#undef FLE_MPF_GFALL
    fle_mpf_vorq[ctx.device] = glu->data;
    return true;
}
