// test-fle-moe-pf-unpack.cpp - CPU test of ggml/src/ggml-cuda/fle-moe-pf-unpack.cuh (FLE_MOE_PF building block, Marble Prefill2).
// 1. unpack: scale(s,k)*q[k] - min(s) == ggml's dequantize_row_* for every weight (bit-identical), Q4_K/Q5_K/Q6_K/IQ4_XS/Q8_0
// 2. fragments: the A fragments of all 32 lanes put back by the PTX m16n8k32 layout give the 16x32 int8 tile of the sub-block
// 3. tile GEMM in the integer domain (as the kernel will compute it, q8_1 activations with d and s) against the float
//    product of the dequantized weights and activations (double), relative error per output
// Build and run: scripts/fle/marble-int/bau_unpack_test.sh (g++ against libggml-base of a CPU build). No GPU.
#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "../ggml/src/ggml-cuda/fle-moe-pf-unpack.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct tcase { ggml_type gt; int ft; const char * name; };

static int fail = 0;

static void check(bool ok, const char * what, const char * name) {
    if (!ok) {
        ++fail;
        printf("FEHLER %s: %s\n", name, what);
    }
}

int main() {
    const tcase cases[] = {
        { GGML_TYPE_Q4_K,   FLE_PF_Q4_K,   "Q4_K"   },
        { GGML_TYPE_Q5_K,   FLE_PF_Q5_K,   "Q5_K"   },
        { GGML_TYPE_Q6_K,   FLE_PF_Q6_K,   "Q6_K"   },
        { GGML_TYPE_IQ4_XS, FLE_PF_IQ4_XS, "IQ4_XS" },
        { GGML_TYPE_Q8_0,   FLE_PF_Q8_0,   "Q8_0"   },
    };
    const int R = 64;     // weight rows (n_ff slice of an expert)
    const int K = 2048;   // n_embd (gate/up input)
    const int T = 37;     // tokens of this expert
    std::mt19937 rng(1215);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // weights with row- and block-wise varying magnitudes, some exact zeros
    std::vector<float> wf((size_t) R*K), af((size_t) T*K);
    for (int i = 0; i < R; ++i) {
        for (int k = 0; k < K; ++k) {
            const float mag = 0.02f * (1.0f + (i % 7)) * (1.0f + ((k / 32) % 5));
            wf[(size_t) i*K + k] = (k % 97 == 0) ? 0.0f : mag * nd(rng);
        }
    }
    for (auto & v : af) {
        v = nd(rng) * 3.0f;
    }

    // activations as q8_1 (what quantize_mmq_q8_1 gives the kernel: per 32 values d and s = d*sum(q))
    const auto * tq81 = ggml_get_type_traits(GGML_TYPE_Q8_1);
    std::vector<block_q8_1> aq((size_t) T*K/32);
    for (int t = 0; t < T; ++t) {
        tq81->from_float_ref(af.data() + (size_t) t*K, aq.data() + (size_t) t*K/32, K);
    }

    for (const tcase & c : cases) {
        const auto * tr = ggml_get_type_traits(c.gt);
        const size_t row_bytes = ggml_row_size(c.gt, K);
        const int    sbb       = fle_pf_sb_bytes(c.ft);
        check((size_t) sbb * (K/256) == row_bytes, "Superblockgroesse", c.name);

        std::vector<uint8_t> wq((size_t) R*row_bytes);
        std::vector<float>   wd((size_t) R*K);
        for (int i = 0; i < R; ++i) {
            tr->from_float_ref(wf.data() + (size_t) i*K, wq.data() + (size_t) i*row_bytes, K);
            tr->to_float(wq.data() + (size_t) i*row_bytes, wd.data() + (size_t) i*K, K);
        }

        // 1. unpack == dequantize, bit for bit
        long n_diff = 0;
        for (int i = 0; i < R; ++i) {
            for (int b = 0; b < K/256; ++b) {
                const uint8_t * sb = wq.data() + (size_t) i*row_bytes + (size_t) b*sbb;
                for (int s = 0; s < 8; ++s) {
                    float sc0, sc1, mn;
                    fle_pf_scale(c.ft, sb, s, sc0, sc1, mn);
                    for (int w = 0; w < 8; ++w) {
                        const uint32_t word = fle_pf_word(c.ft, sb, s, w);
                        for (int e = 0; e < 4; ++e) {
                            const int   k  = 4*w + e;
                            const int   q  = (int8_t) ((word >> (8*e)) & 0xFF);
                            const float sc = k < 16 ? sc0 : sc1;
                            const float v  = c.ft == FLE_PF_Q4_K || c.ft == FLE_PF_Q5_K ? sc * q - mn : sc * q;
                            const float r  = wd[(size_t) i*K + b*256 + s*32 + k];
                            if (!(v == r)) {
                                if (n_diff < 3) {
                                    printf("  %s Zeile %d sb %d sub %d k %d: %.9g gegen %.9g\n", c.name, i, b, s, k, v, r);
                                }
                                ++n_diff;
                            }
                        }
                    }
                }
            }
        }
        check(n_diff == 0, "Entpacken weicht von dequantize ab", c.name);

        // 2. fragments of all lanes put back by the PTX layout
        long n_frag = 0;
        for (int i0 = 0; i0 < R; i0 += 16) {
            for (int s = 0; s < 8; ++s) {
                int8_t tile[16][32];
                for (int lane = 0; lane < 32; ++lane) {
                    const uint8_t * r0 = wq.data() + (size_t) (i0 + lane/4)     * row_bytes;
                    const uint8_t * r8 = wq.data() + (size_t) (i0 + lane/4 + 8) * row_bytes;
                    uint32_t a[4];
                    fle_pf_frag_a(c.ft, r0, r8, s, lane, a);
                    for (int e = 0; e < 4; ++e) {
                        const int g = lane/4, k = 4*(lane%4) + e;
                        tile[g    ][k     ] = (int8_t) (a[0] >> (8*e));
                        tile[g + 8][k     ] = (int8_t) (a[1] >> (8*e));
                        tile[g    ][k + 16] = (int8_t) (a[2] >> (8*e));
                        tile[g + 8][k + 16] = (int8_t) (a[3] >> (8*e));
                    }
                }
                for (int r = 0; r < 16; ++r) {
                    for (int k = 0; k < 32; ++k) {
                        const uint32_t word = fle_pf_word(c.ft, wq.data() + (size_t) (i0 + r)*row_bytes, s, k/4);
                        n_frag += tile[r][k] != (int8_t) (word >> (8*(k%4)));
                    }
                }
            }
        }
        check(n_frag == 0, "Fragmentlage falsch", c.name);

        // 3. integer-domain tile GEMM (first super-block column of every row is sub-block 0..7 of b = 0..K/256-1)
        double max_rel = 0.0;
        for (int i = 0; i < R; ++i) {
            for (int t = 0; t < T; ++t) {
                float  acc = 0.0f;
                double ref = 0.0, mag = 0.0;
                for (int b = 0; b < K/256; ++b) {
                    const uint8_t * sb = wq.data() + (size_t) i*row_bytes + (size_t) b*sbb;
                    for (int s = 0; s < 8; ++s) {
                        const block_q8_1 & ab = aq[(size_t) t*K/32 + b*8 + s];
                        const float da = fle_pf_f16((const uint8_t *) &ab);       // d @0
                        const float sa = fle_pf_f16((const uint8_t *) &ab + 2);   // s = d*sum(q) @2
                        float sc0, sc1, mn;
                        fle_pf_scale(c.ft, sb, s, sc0, sc1, mn);
                        int dot0 = 0, dot1 = 0;
                        for (int w = 0; w < 8; ++w) {
                            const uint32_t word = fle_pf_word(c.ft, sb, s, w);
                            for (int e = 0; e < 4; ++e) {
                                const int k = 4*w + e;
                                const int p = (int8_t) (word >> (8*e)) * (int) ab.qs[k];
                                (k < 16 ? dot0 : dot1) += p;
                            }
                        }
                        if (sc0 == sc1) {
                            acc += sc0 * da * (float) (dot0 + dot1);
                        } else {
                            acc += sc0 * da * (float) dot0 + sc1 * da * (float) dot1;
                        }
                        acc -= mn * sa;
                        for (int k = 0; k < 32; ++k) {
                            const double wv = wd[(size_t) i*K + b*256 + s*32 + k];
                            const double av = (double) da * ab.qs[k];
                            ref += wv * av;
                            mag += std::fabs(wv * av);
                        }
                    }
                }
                const double rel = std::fabs(acc - ref) / (mag + 1e-30);
                if (rel > max_rel) {
                    max_rel = rel;
                }
            }
        }
        // the min term uses s = d*sum(q) stored as f16 (as MMQ does), so allow f16 rounding of that term
        const double tol = (c.ft == FLE_PF_Q4_K || c.ft == FLE_PF_Q5_K) ? 2e-3 : 1e-5;
        check(max_rel <= tol, "Kachel-GEMM ausserhalb der Toleranz", c.name);
        printf("%-6s entpacken: %ld Abweichungen von %d | Fragmente: %ld falsch | Kachel-GEMM: max. rel. Fehler %.2e (Grenze %.0e)\n",
                c.name, n_diff, R*K, n_frag, max_rel, tol);
    }
    printf(fail ? "NICHT BESTANDEN (%d)\n" : "BESTANDEN\n", fail);
    return fail ? 1 : 0;
}
