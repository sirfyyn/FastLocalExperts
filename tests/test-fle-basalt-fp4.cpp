// Adapted from Basalt tests/kernels/moe_fp4_tma_test.cpp @ cad2bacd (v0.10.0) (MIT, Copyright (c) 2026 Jesús Gulfo)
// test-fle-basalt-fp4: the prompt chain's NVFP4 experts (src/prefill/moe_fp4.cu: quantize_tokens, plan_blocks, run_stacked) over three stacked expert
// tensors as FLE keeps them, against CPU references.  Synthetic NVFP4 experts (sub-block scales from subnormal to 2^3, every code), no model.
// One FP4 term an activation (4 bit) and two (about 8 bit).  Each check fails the test:
//   - the plan against a CPU count; one term: the token planes bitwise against a CPU rounding, two terms: the planes' sum within 1/20 of each 16 values'
//     largest one (one term: a quarter);
//   - H (BF16) against a double SwiGLU (matrix scales from the table) of the products on those codes; the down product on H's codes in double,
//     BF16 rows the FP32 rows rounded;
//   - quantize_tokens_f16 gives the planes quantize_tokens gives for the same values;
//   - a zero token gives zero rows, nothing is written past the last row, a row's result does not depend on its neighbours.
// Second weight terms (basalt/kernels/fle_fp4_rest.hpp), for some experts of each role (their own slots, gate/up and down apart):
//   - on the CPU: the two decompositions of every (base code, field) pair, word-wise as the kernels compute them, against the E2M3 value;
//   - the prompt kernels with fields against the same references as above, the second weight term x the first activation term only; experts without a
//     slot give the bits of the run without fields;
//   - the decode tiles (moe_tile.cu) with and without fields against a double reference, 1 to 8 rows, every form the same bits; again the bits of the
//     run without fields where an expert has none.
//   test-fle-basalt-fp4            the checks       test-fle-basalt-fp4 --bench    us a layer at 4096 and 8256 tokens, 4 / 8 bit       (exit 77: no GPU)
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/fle_fp4_rest.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused_iq.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_fp4_kq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace fp4 = basalt::prefill::fp4;
namespace rs = basalt::kernels::rest;
namespace moe = basalt::kernels::moe;

constexpr int N = 2048, FF = 512, E = 256, TOPK = 8;
constexpr size_t GU_ROW = (size_t) N / 64 * 36, D_ROW = (size_t) FF / 64 * 36;
constexpr int64_t GUARD = 64;   // rows past the last that must stay untouched

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "test-fle-basalt-fp4: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 16)), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};
template <typename T> void up(const Dev& d, const std::vector<T>& v) {
    ck(cudaMemcpy(d.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}
template <typename T> std::vector<T> down(const Dev& d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d.p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

template <typename F> void parallel(int n, F f) {
    const int nt = (int) std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
}

int failures = 0;
std::mutex fail_mu;
void fail(const std::string& what) {
    std::lock_guard<std::mutex> lk(fail_mu);
    if (++failures <= 20) std::printf("  FAIL %s\n", what.c_str());
}

float bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t to_bf16(float f) {   // round to nearest even (finite values)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
bool same_bits(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

float e4m3_value(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    return e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
}
float e2m1_value(unsigned c) {
    static const float v[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (c & 8u) ? -v[c & 7u] : v[c & 7u];
}
// the nearest UE4M3 code, ties to the even code, saturating at 448 (126)
uint8_t e4m3_code(float v) {
    static const std::array<float, 127> tab = [] {
        std::array<float, 127> t{};
        for (int c = 0; c < 127; ++c) t[(size_t) c] = e4m3_value((uint8_t) c);
        return t;
    }();
    if (!(v > 0.0f)) return 0;
    if (v >= 448.0f) return 126;
    int lo = 0, hi = 126;   // the largest code at or below v
    while (hi > lo) {
        const int mid = (lo + hi + 1) >> 1;
        if (tab[(size_t) mid] <= v) lo = mid; else hi = mid - 1;
    }
    if (lo == 126) return 126;
    const float a = tab[(size_t) lo], b = tab[(size_t) (lo + 1)], mid = 0.5f * (a + b);
    return (uint8_t) (v < mid ? lo : v > mid ? lo + 1 : (lo & 1 ? lo + 1 : lo));
}
// the nearest E2M1 code, ties to the even code, saturating at 6; the sign bit is the value's, a negative zero's too
unsigned e2m1_code(float v) {
    static const float val[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float a = std::fabs(v);
    unsigned c = 7;
    for (unsigned i = 0; i < 7; ++i) {
        const float mid = 0.5f * (val[i] + val[i + 1]);
        if (a < mid || (a == mid && (i & 1) == 0)) { c = i; break; }
    }
    return (std::signbit(v) ? 8u : 0u) | c;
}

// A row's FP4 rounding as the quantizers do it: q[i] the E2M1 value times its UE4M3 scale, the token scale g apart;
// codes and scales the bytes the token planes hold (16 values' 8 bytes, value j in byte j's low nibble and value j + 8
// in its high one; a UE4M3 byte per 16 values).  `tokens`: quantize_tokens' order of the reciprocal's product; else quantize_bf16's.
struct A4 {
    float g = 0.0f;
    std::vector<float> sd, q;
    std::vector<float> q1;   // the first activation term's share of q (what the second weight term is multiplied by)
    std::vector<uint8_t> codes, scales;
};
A4 round_row(const float* x, int n, bool tokens) {
    A4 a;
    a.sd.resize((size_t) n / 16);
    a.q.resize((size_t) n);
    a.codes.assign((size_t) n / 2, 0);
    a.scales.resize((size_t) n / 16);
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    a.g = amax * (1.0f / (6.0f * 448.0f));
    const float raw_g = a.g > 0.0f ? 1.0f / a.g : 0.0f;
    const float inv_g = std::isfinite(raw_g) ? raw_g : 0.0f;
    for (int b = 0; b < n / 16; ++b) {
        float bm = 0.0f;
        for (int j = 0; j < 16; ++j) bm = std::max(bm, std::fabs(x[16 * b + j]));
        const uint8_t sb = e4m3_code(bm * inv_g * (1.0f / 6.0f));
        const float sd = e4m3_value(sb);
        float inv;
        if (tokens) {
            const float sd_g = sd * a.g;
            const float raw = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
            inv = std::isfinite(raw) ? raw : 0.0f;
        } else {
            inv = sd > 0.0f ? 1.0f / (sd * a.g) : 0.0f;
        }
        a.sd[(size_t) b] = sd;
        a.scales[(size_t) b] = sb;
        for (int j = 0; j < 16; ++j) {
            const unsigned c = e2m1_code(x[16 * b + j] * inv);
            a.q[(size_t) (16 * b + j)] = e2m1_value(c) * sd;
            a.codes[(size_t) (8 * b + (j & 7))] |= (uint8_t) (c << (j < 8 ? 0 : 4));
        }
    }
    return a;
}

// 256 experts in three stacked tensors, matrix scales {s_gate, s_up, s_down, 0} in a table
struct Experts {
    std::vector<uint8_t> gate, up, down;
    std::vector<float> scale;
};
Experts make_experts(uint32_t seed) {
    Experts x;
    x.gate.resize((size_t) E * FF * GU_ROW);
    x.up.resize((size_t) E * FF * GU_ROW);
    x.down.resize((size_t) E * N * D_ROW);
    x.scale.assign((size_t) E * 4, 0.0f);
    parallel(E, [&](int e) {
        std::mt19937 rng(seed + (uint32_t) e);
        auto fill = [&](uint8_t* dst, size_t bytes) {   // per 64 values: 4 UE4M3 scales (exponent field 0-10), 32 code bytes
            for (size_t o = 0; o < bytes; o += 36) {
                for (int s = 0; s < 4; ++s) {
                    const uint32_t ex = rng() % 11u, m = rng() % 8u;
                    dst[o + (size_t) s] = (uint8_t) (ex << 3 | m);
                }
                for (int c = 4; c < 36; ++c) dst[o + (size_t) c] = (uint8_t) rng();
            }
        };
        fill(x.gate.data() + (size_t) e * FF * GU_ROW, FF * GU_ROW);
        fill(x.up.data() + (size_t) e * FF * GU_ROW, FF * GU_ROW);
        fill(x.down.data() + (size_t) e * N * D_ROW, N * D_ROW);
        std::uniform_real_distribution<float> ts(0.004f, 0.03f);
        for (int i = 0; i < 3; ++i) x.scale[(size_t) e * 4 + (size_t) i] = ts(rng);
    });
    return x;
}
// a row of NVFP4 blocks as floats (ggml's rule: bit 7 of a scale ignored, 0x7F as 0)
void nvfp4_row(const uint8_t* p, float* out, int n) {
    for (int b = 0; b < n / 64; ++b, p += 36)
        for (int s = 0; s < 4; ++s) {
            const uint8_t c = p[s] & 0x7f;
            const float d = c == 0x7f ? 0.0f : e4m3_value(c);
            for (int j = 0; j < 16; ++j) out[64 * b + 16 * s + j] = d * e2m1_value((p[4 + 8 * s + (j & 7)] >> (j < 8 ? 0 : 4)) & 15u);
        }
}
// The second weight terms of some experts: field words [slot][rows][K / 16] per role, the slot table {gate and up, down}[256] (-1: none)
struct Fields {
    std::vector<uint32_t> gate, up, down;
    std::vector<int32_t> slot;
    int n[2] = {0, 0};
};
constexpr size_t FW = (size_t) N * FF / 16;   // words of one expert's role
Fields make_fields(const Experts& X, uint32_t seed) {
    Fields f;
    f.slot.assign((size_t) 2 * E, -1);
    for (int e = 0; e < E; ++e) {
        if (e % 3 != 1) f.slot[(size_t) e] = f.n[0]++;
        if (e % 4 != 2) f.slot[(size_t) (E + e)] = f.n[1]++;
    }
    f.gate.resize((size_t) f.n[0] * FW);
    f.up.resize((size_t) f.n[0] * FW);
    f.down.resize((size_t) f.n[1] * FW);
    parallel(E, [&](int e) {
        std::mt19937 rng(seed + (uint32_t) e);
        auto fill = [&](const uint8_t* b, uint32_t* w) {   // any field, but 2 or 3 under a zero code (FORMAT.md 3.1)
            for (size_t i = 0; i < FW; ++i) {
                uint32_t u[2];
                std::memcpy(u, b + (i / 4) * 36 + 4 + 8 * (i % 4), 8);
                const auto zero = [](uint32_t v) { return ~(v | v >> 1 | v >> 2) & 0x11111111u; };
                w[i] = (uint32_t) rng() | zero(u[0]) << 1 | zero(u[1]) << 3;
            }
        };
        const int a = f.slot[(size_t) e], d = f.slot[(size_t) (E + e)];
        if (a >= 0) {
            fill(X.gate.data() + (size_t) e * FF * GU_ROW, f.gate.data() + (size_t) a * FW);
            fill(X.up.data() + (size_t) e * FF * GU_ROW, f.up.data() + (size_t) a * FW);
        }
        if (d >= 0) fill(X.down.data() + (size_t) e * N * D_ROW, f.down.data() + (size_t) d * FW);
    });
    return f;
}
// what the fields add to a row of n values (w: its n / 16 words); `prompt`: the FP4 kernels' rule, nothing under a scale byte below 0x18
void fields_row(const uint8_t* p, const uint32_t* w, float* out, int n, bool prompt) {
    for (int b = 0; b < n / 64; ++b, p += 36)
        for (int s = 0; s < 4; ++s) {
            const uint8_t c = p[s] & 0x7f;
            const float d = c == 0x7f || (prompt && c < 0x18) ? 0.0f : e4m3_value(c);
            for (int j = 0; j < 16; ++j) {
                const unsigned code = (p[4 + 8 * s + (j & 7)] >> (j < 8 ? 0 : 4)) & 15u;
                out[64 * b + 16 * s + j] = d * ((float) rs::e2m3_value(code, rs::field_of(w[4 * b + s], j)) - e2m1_value(code));
            }
        }
}
struct DevFields {
    Dev gate, up, down, slot;
    rs::Rest r;
    explicit DevFields(const Fields& f) : gate(f.gate.size() * 4), up(f.up.size() * 4), down(f.down.size() * 4), slot(f.slot.size() * 4) {
        ::up(gate, f.gate); ::up(up, f.up); ::up(down, f.down); ::up(slot, f.slot);
        r.data[0] = gate.as<uint8_t>(); r.data[1] = up.as<uint8_t>(); r.data[2] = down.as<uint8_t>();
        r.slot = slot.as<int32_t>();
        r.n_slot[0] = f.n[0]; r.n_slot[1] = f.n[1];
    }
};
// the word arithmetic of both decompositions, for every base code and field at every place of a word
void check_codes() {
    int bad = 0;
    for (unsigned code = 0; code < 16; ++code)
        for (unsigned f = 0; f < 4; ++f) {
            if ((code & 7u) == 0 && f < 2) continue;
            for (int place = 0; place < 16; ++place) {   // value `place` of a sub-block, the others hold other codes
                uint32_t u[2] = {0x2f5a81c3u, 0x7e09b6d4u}, w = 0xeb9ee7bau;
                const int j = place & 7, nib = 2 * (j & 3) + (place >> 3), k = j >> 2;
                u[k] = (u[k] & ~(15u << 4 * nib)) | code << 4 * nib;
                w = (w & ~(3u << (4 * nib + 2 * k))) | f << (4 * nib + 2 * k);
                const uint32_t r = k == 0 ? rs::fields0(w) : rs::fields1(w);
                uint32_t lo, hi;
                rs::e2m3_bytes(u[k], r, lo, hi);
                const unsigned c6 = ((place < 8 ? lo : hi) >> 8 * (j & 3)) & 0xffu;
                const int m = c6 & 7, e = c6 >> 3 & 3;
                double v = e == 0 ? m / 8.0 : std::ldexp(1.0 + m / 8.0, e - 1);
                if (c6 & 32u) v = -v;
                const unsigned q = rs::second_codes(u[k], r) >> 4 * nib & 15u;
                const double want = rs::e2m3_value(code, f), sum = e2m1_value(code) + 0.25 * e2m1_value(q);
                if (c6 > 63u || v != want || sum != want || rs::field_of(w, place) != f) ++bad;
            }
        }
    for (unsigned b = 0; b < 127; ++b) {
        const unsigned q = rs::quarter_scales(b << 8 | 0x7e0017u) >> 8 & 0xffu;
        if (b < 0x18 ? q != 0 : e4m3_value((uint8_t) q) != 0.25f * e4m3_value((uint8_t) b)) ++bad;
    }
    if (bad) fail("codes: " + std::to_string(bad) + " wrong decompositions");
    std::printf("codes: E2M3 bytes, second FP4 codes and quarter scales on the CPU -> %s\n", bad ? "FAIL" : "ok");
}
struct DevExperts {
    Dev gate, up, down, scale;
    explicit DevExperts(const Experts& x) : gate(x.gate.size()), up(x.up.size()), down(x.down.size()), scale(x.scale.size() * 4) {
        ::up(gate, x.gate); ::up(up, x.up); ::up(down, x.down); ::up(scale, x.scale);
    }
};

// values from the GPU's planes (codes and scales of `terms` FP4 terms), in units of the token scale: token planes, or a row of the tiled planes
std::vector<float> plane_values(const uint8_t* codes, const uint8_t* scales, int n, int terms, int use = 2) {
    std::vector<float> q((size_t) n, 0.0f);
    for (int b = 0; b < n / 16; ++b)
        for (int t = 0; t < std::min(terms, use); ++t) {
            const int lb = terms == 1 ? b : (b / 8) * 16 + b % 8 + 8 * t;
            const float d = e4m3_value(scales[lb]);
            for (int j = 0; j < 16; ++j) q[(size_t) (16 * b + j)] += d * e2m1_value((codes[8 * lb + (j & 7)] >> (j < 8 ? 0 : 4)) & 15u);
        }
    return q;
}
std::vector<float> tile_values(const uint8_t* a4h, size_t pos, int terms, int use = 2) {
    const int nkt = FF / 128 * terms, rr = (int) (pos % 64);
    const uint8_t* tile = a4h + pos / 64 * (size_t) nkt * 4608;
    std::vector<uint8_t> codes((size_t) nkt * 64), scales((size_t) nkt * 8);
    for (int k = 0; k < nkt; ++k) {
        for (int c = 0; c < 4; ++c) std::memcpy(&codes[(size_t) (k * 64 + 16 * c)], tile + (size_t) k * 4608 + rr * 64 + ((c ^ ((rr >> 1) & 3)) << 4), 16);
        std::memcpy(&scales[(size_t) k * 8], tile + (size_t) k * 4608 + 4096 + rr * 8, 8);
    }
    return plane_values(codes.data(), scales.data(), FF, terms, use);
}

struct Routing {
    int T = 0;
    std::vector<int32_t> bounds, ids;   // E + 1 row bounds; row -> token
    int64_t rows() const { return bounds[(size_t) E]; }
};
Routing from_lists(int T, const std::vector<std::vector<int32_t>>& lists) {
    Routing r;
    r.T = T;
    r.bounds.assign((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) {
        r.bounds[(size_t) e + 1] = r.bounds[(size_t) e] + (int32_t) lists[(size_t) e].size();
        r.ids.insert(r.ids.end(), lists[(size_t) e].begin(), lists[(size_t) e].end());
    }
    return r;
}

// tokens drawn from a normal times 2^U(-6, 3) per 16 values; token 0 is zero, token 1 has every other block zero,
// token 2 is small with one large block, token 3 is large
std::vector<float> make_tokens(int T, std::mt19937& rng) {
    std::vector<float> x((size_t) T * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ex(-6.0f, 3.0f);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < N; c += 16) {
            const float m = std::exp2(ex(rng));
            for (int j = 0; j < 16; ++j) x[(size_t) t * N + (size_t) (c + j)] = nd(rng) * m;
        }
    std::fill(x.begin(), x.begin() + N, 0.0f);
    for (int c = 0; c < N; c += 32) std::fill(x.begin() + N + c, x.begin() + N + c + 16, 0.0f);
    for (int c = 0; c < N; ++c) x[(size_t) 2 * N + (size_t) c] *= c / 16 == 5 ? 1e3f : 1e-6f;
    for (int c = 0; c < N; ++c) x[(size_t) 3 * N + (size_t) c] *= 1e4f;
    return x;
}

// Edge counts at named experts (empty, one row, tile and block boundaries, a middle expert), small ones elsewhere.
// Every expert of four or more rows reads tokens 0-3.  `moved`: each expert's rows reversed and rotated.
std::vector<std::vector<int32_t>> edge_lists(int T, std::mt19937& rng) {
    std::vector<int> cnt((size_t) E);
    for (int e = 0; e < E; ++e) cnt[(size_t) e] = (int) (rng() % 41u);
    const int named[][2] = {{0, 0},     {1, 1},     {2, 2},     {3, 63},    {4, 64},    {5, 65},    {6, 191},
                            {7, 192},   {8, 193},   {9, 383},   {10, 384},  {11, 385},  {126, 400}, {127, 577},
                            {128, 0},   {129, 1200}, {130, 129}, {254, 128}, {255, 191}};
    for (const auto& nc : named) cnt[(size_t) nc[0]] = std::min(nc[1], T);
    std::vector<std::vector<int32_t>> lists((size_t) E);
    std::vector<int32_t> pool((size_t) T);
    for (int e = 0; e < E; ++e) {
        const int c = cnt[(size_t) e];
        std::vector<int32_t>& l = lists[(size_t) e];
        for (int t = 0; t < std::min(c, 4); ++t) l.push_back(t);
        for (int t = 0; t < T; ++t) pool[(size_t) t] = t;
        for (int i = 4; i < c; ++i) {   // a partial shuffle of tokens 4..T-1
            const int k = i + (int) (rng() % (uint32_t) (T - i));
            std::swap(pool[(size_t) i], pool[(size_t) k]);
            l.push_back(pool[(size_t) i]);
        }
        std::sort(l.begin(), l.end());
    }
    return lists;
}
std::vector<std::vector<int32_t>> moved(std::vector<std::vector<int32_t>> lists) {
    for (auto& l : lists) {
        std::reverse(l.begin(), l.end());
        if (!l.empty()) std::rotate(l.begin(), l.begin() + (std::ptrdiff_t) (l.size() / 3), l.end());
    }
    return lists;
}

// the read: each token's top 8 of 256 experts by weighted random keys (expert weights e^(0.6 N)), rows in token order
Routing read_routing(int T, std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> u(1e-12, 1.0);
    std::vector<double> w((size_t) E);
    for (auto& v : w) v = std::exp(0.6 * nd(rng));
    std::vector<std::vector<int32_t>> lists((size_t) E);
    std::vector<std::pair<double, int>> key((size_t) E);
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < E; ++e) key[(size_t) e] = {std::log(u(rng)) / w[(size_t) e], e};
        std::partial_sort(key.begin(), key.begin() + TOPK, key.end(), [](auto a, auto b) { return a.first > b.first; });
        for (int k = 0; k < TOPK; ++k) lists[(size_t) key[(size_t) k].second].push_back(t);
    }
    return from_lists(T, lists);
}

struct Run {
    std::vector<int32_t> tile_off, blk_off, blk_gate;
    std::vector<uint8_t> a4x, a4h;
    int tx = 1, th = 1;   // FP4 terms of the input and of H
    std::vector<float> gsx, gsh, out32;
    std::vector<uint16_t> h, out16;
    bool guard_ok = true;
    float us = 0.0f;
};

// One layer as the prompt path runs it; `bf16`: the down product's BF16 rows (dm16), else FP32 rows; `reps` > 0: timed
Run run_layer(const Routing& R, const Dev& x, const DevExperts& w, bool bf16, bool two_x, bool two_h, int reps = 0, const rs::Rest* rest = nullptr) {
    const int64_t rows = R.rows();
    const size_t osz = bf16 ? 2 : 4;
    Dev bounds(((size_t) E + 1) * 4), ids((size_t) rows * 4), a4x(fp4::token_bytes(R.T, two_x ? 2 * N : N)), gsx((size_t) R.T * 4);
    Dev tile_off(((size_t) E + 1) * 4), blk_off(((size_t) E + 1) * 4), blk_gate(((size_t) E + 1) * 4);
    Dev h((size_t) (rows + GUARD) * FF * 2), a4h(fp4::a4_bytes(rows, two_h ? 2 * FF : FF, E)), gsh(fp4::scale_count(rows, E) * 4);
    Dev out((size_t) (rows + GUARD) * N * osz);
    up(bounds, R.bounds);
    up(ids, R.ids);
    ck(cudaMemset(h.p, 0xA5, (size_t) (rows + GUARD) * FF * 2), "memset h");
    ck(cudaMemset(out.p, 0xA5, (size_t) (rows + GUARD) * N * osz), "memset out");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    auto layer = [&] {
        fp4::quantize_tokens(x.as<float>(), R.T, N, N, a4x.p, gsx.as<float>(), s, two_x);
        fp4::plan_blocks(bounds.as<int32_t>(), E, tile_off.as<int32_t>(), blk_off.as<int32_t>(), s, blk_gate.as<int32_t>());
        fp4::Stacked b;
        b.n = E;
        b.gate = w.gate.as<uint8_t>(); b.up = w.up.as<uint8_t>(); b.down = w.down.as<uint8_t>();
        b.g_stride = b.u_stride = (size_t) FF * GU_ROW; b.d_stride = (size_t) N * D_ROW;
        b.scale = w.scale.as<float>();
        b.bounds = bounds.as<int32_t>(); b.tile_off = tile_off.as<int32_t>(); b.blk_off = blk_off.as<int32_t>(); b.blk_gate = blk_gate.as<int32_t>();
        b.ids = ids.as<int32_t>();
        b.a4x = a4x.p; b.gsx = gsx.as<float>();
        b.tokens = R.T; b.total_rows = rows;
        b.two_x = two_x; b.two_h = two_h;
        b.h_bf16 = h.as<uint16_t>(); b.a4h = a4h.p; b.gsh = gsh.as<float>();
        if (bf16) b.dm16 = out.as<uint16_t>(); else b.dm = out.as<float>();
        b.n_embd = N; b.ff = FF;
        if (rest != nullptr) b.rest = *rest;
        fp4::run_stacked(b, s);
    };
    Run r;
    r.tx = two_x ? 2 : 1;
    r.th = two_h ? 2 : 1;
    layer();
    ck(cudaStreamSynchronize(s), "layer");
    if (reps > 0) {
        for (int w = 0; w < 2; ++w) layer();
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        ck(cudaEventRecord(e0, s), "record");
        for (int i = 0; i < reps; ++i) layer();
        ck(cudaEventRecord(e1, s), "record");
        ck(cudaEventSynchronize(e1), "timed layers");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        r.us = 1e3f * ms / (float) reps;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        ck(cudaStreamDestroy(s), "stream");
        return r;
    }
    ck(cudaStreamDestroy(s), "stream");
    r.tile_off = down<int32_t>(tile_off, (size_t) E + 1);
    r.blk_off = down<int32_t>(blk_off, (size_t) E + 1);
    r.blk_gate = down<int32_t>(blk_gate, (size_t) E + 1);
    r.a4x = down<uint8_t>(a4x, fp4::token_bytes(R.T, two_x ? 2 * N : N));
    r.a4h = down<uint8_t>(a4h, fp4::a4_bytes(rows, two_h ? 2 * FF : FF, E));
    r.gsx = down<float>(gsx, (size_t) R.T);
    r.gsh = down<float>(gsh, fp4::scale_count(rows, E));
    std::vector<uint16_t> hh = down<uint16_t>(h, (size_t) (rows + GUARD) * FF);
    for (size_t i = (size_t) rows * FF; i < hh.size(); ++i) r.guard_ok = r.guard_ok && hh[i] == 0xA5A5u;
    hh.resize((size_t) rows * FF);
    r.h = std::move(hh);
    if (bf16) {
        std::vector<uint16_t> o = down<uint16_t>(out, (size_t) (rows + GUARD) * N);
        for (size_t i = (size_t) rows * N; i < o.size(); ++i) r.guard_ok = r.guard_ok && o[i] == 0xA5A5u;
        o.resize((size_t) rows * N);
        r.out16 = std::move(o);
    } else {
        std::vector<float> o = down<float>(out, (size_t) (rows + GUARD) * N);
        for (size_t i = (size_t) rows * N; i < o.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &o[i], 4);
            r.guard_ok = r.guard_ok && u == 0xA5A5A5A5u;
        }
        o.resize((size_t) rows * N);
        r.out32 = std::move(o);
    }
    return r;
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

void check_plan(const char* name, const Routing& R, const Run& r) {
    int32_t t = 0, b = 0, g = 0;
    for (int e = 0; e <= E; ++e) {
        if (r.tile_off[(size_t) e] != t || r.blk_off[(size_t) e] != b || r.blk_gate[(size_t) e] != g) {
            fail(std::string(name) + ": plan_blocks offsets at expert " + std::to_string(e));
            return;
        }
        if (e == E) break;
        const int c = R.bounds[(size_t) e + 1] - R.bounds[(size_t) e];
        t += (c + 63) / 64;
        b += (c + 127) / 128;
        g += (c + 191) / 192;
    }
}

// a token's code bytes, scale bytes and token scale against the CPU rounding's, bitwise
bool planes_equal(const A4& c, const uint8_t* codes, const uint8_t* scales, float g) {
    return same_bits(c.g, g) && std::memcmp(c.codes.data(), codes, c.codes.size()) == 0 &&
           std::memcmp(c.scales.data(), scales, c.scales.size()) == 0;
}

// largest |value - x| of each 16 values against their largest |x|
double block_error(const float* x, const std::vector<float>& q, float g) {
    double worst = 0;
    for (size_t b = 0; b < q.size(); b += 16) {
        double m = 0, d = 0;
        for (size_t j = b; j < b + 16; ++j) {
            m = std::max(m, (double) std::fabs(x[j]));
            d = std::max(d, std::fabs((double) q[j] * g - (double) x[j]));
        }
        if (m > (double) g * 0.75) worst = std::max(worst, d / m);   // (below that a block's scales leave UE4M3's normal range under the row's scale)
    }
    return worst;
}
// The token planes' values (what the products use): one term bitwise the CPU rounding, two terms within 1/20 of a block's largest value
std::vector<A4> check_tokens(const char* name, const Routing& R, const std::vector<float>& x, const Run& r) {
    std::vector<A4> a((size_t) R.T);
    std::atomic<int> bad{0};
    std::vector<double> err((size_t) R.T);
    const size_t cb = (size_t) N / 2 * (size_t) r.tx, sb = (size_t) N / 16 * (size_t) r.tx;
    const uint8_t* scales = r.a4x.data() + (size_t) R.T * cb;
    parallel(R.T, [&](int t) {
        const float* xt = x.data() + (size_t) t * N;
        A4& c = a[(size_t) t];
        c = round_row(xt, N, true);
        const uint8_t *pc = r.a4x.data() + (size_t) t * cb, *ps = scales + (size_t) t * sb;
        if (r.tx == 1 && !planes_equal(c, pc, ps, r.gsx[(size_t) t]) && bad.fetch_add(1) == 0)
            fail(std::string(name) + ": token planes differ from the CPU rounding at token " + std::to_string(t));
        if (!same_bits(c.g, r.gsx[(size_t) t]) && bad.fetch_add(1) == 0) fail(std::string(name) + ": token scale of token " + std::to_string(t));
        c.q = plane_values(pc, ps, N, r.tx);
        c.q1 = plane_values(pc, ps, N, r.tx, 1);
        err[(size_t) t] = block_error(xt, c.q, c.g);
        if (err[(size_t) t] > (r.tx == 1 ? 0.25 : 0.05) && bad.fetch_add(1) == 0)
            fail(std::string(name) + ": token " + std::to_string(t) + " is off by " + std::to_string(err[(size_t) t]) + " of a block's largest value");
    });
    std::printf("  %s: token planes of %d tokens, %d term(s), worst error %.4f of a block's largest value -> %s\n", name, R.T, r.tx,
                *std::max_element(err.begin(), err.end()), bad.load() ? "FAIL" : "ok");
    return a;
}

// H and the down rows against double references, on every row or on `sample`d ones (each expert's first and last row
// and every 97th)
void check_products(const char* name, const Routing& R, const std::vector<A4>& tok, const Experts& X,
                    const Run& r16, const Run* r32, bool sample, const Fields* F = nullptr) {
    std::atomic<int64_t> checked{0}, bad_h{0}, bad_s{0}, bad_d{0}, bad_b{0};
    std::mutex mu;
    double worst_h = 0, worst_d = 0;
    parallel(E, [&](int e) {
        const int32_t r0 = R.bounds[(size_t) e], r1 = R.bounds[(size_t) e + 1];
        if (r1 == r0) return;
        std::vector<float> wgu((size_t) 2 * FF * N), wd((size_t) N * FF);
        for (int o = 0; o < 2 * FF; ++o)
            nvfp4_row((o < FF ? X.gate : X.up).data() + ((size_t) e * FF + (size_t) (o % FF)) * GU_ROW, wgu.data() + (size_t) o * N, N);
        for (int o = 0; o < N; ++o) nvfp4_row(X.down.data() + ((size_t) e * N + (size_t) o) * D_ROW, wd.data() + (size_t) o * FF, FF);
        const int sg = F ? F->slot[(size_t) e] : -1, sd = F ? F->slot[(size_t) (E + e)] : -1;
        std::vector<float> fgu(sg >= 0 ? (size_t) 2 * FF * N : 0), fd(sd >= 0 ? (size_t) N * FF : 0);
        for (int o = 0; o < 2 * FF && sg >= 0; ++o)
            fields_row((o < FF ? X.gate : X.up).data() + ((size_t) e * FF + (size_t) (o % FF)) * GU_ROW,
                       (o < FF ? F->gate : F->up).data() + (size_t) sg * FW + (size_t) (o % FF) * (N / 16), fgu.data() + (size_t) o * N, N, true);
        for (int o = 0; o < N && sd >= 0; ++o)
            fields_row(X.down.data() + ((size_t) e * N + (size_t) o) * D_ROW, F->down.data() + (size_t) sd * FW + (size_t) o * (FF / 16), fd.data() + (size_t) o * FF, FF, true);
        float tail[4];
        std::memcpy(tail, X.scale.data() + (size_t) e * 4, 16);
        std::vector<double> ref((size_t) std::max(N, FF));
        std::vector<float> hrow((size_t) FF);
        double wh = 0, wdn = 0;
        for (int32_t row = r0; row < r1; ++row) {
            if (sample && row != r0 && row != r1 - 1 && row % 97 != 0) continue;
            ++checked;
            const A4& t = tok[(size_t) R.ids[(size_t) row]];
            const uint16_t* h = r16.h.data() + (size_t) row * FF;
            double hmax = 0;
            for (int f = 0; f < FF; ++f) {
                const float* wg = wgu.data() + (size_t) f * N;
                const float* wu = wgu.data() + (size_t) (FF + f) * N;
                double ag = 0, au = 0;
                for (int k = 0; k < N; ++k) {
                    ag += (double) wg[k] * t.q[(size_t) k];
                    au += (double) wu[k] * t.q[(size_t) k];
                }
                for (int k = 0; k < N && sg >= 0; ++k) {
                    ag += (double) fgu[(size_t) f * N + (size_t) k] * t.q1[(size_t) k];
                    au += (double) fgu[(size_t) (FF + f) * N + (size_t) k] * t.q1[(size_t) k];
                }
                const double gd = ag * t.g * tail[0], ud = au * t.g * tail[1];
                ref[(size_t) f] = tail[2] * ud * gd / (1.0 + std::exp(-gd));
                hmax = std::max(hmax, std::fabs(ref[(size_t) f]));
            }
            bool hok = true;
            for (int f = 0; f < FF; ++f) {
                const double d = std::fabs((double) bf16(h[f]) - ref[(size_t) f]);
                hok = hok && std::isfinite(bf16(h[f])) && d <= (0.00390625 + 1e-5) * std::fabs(ref[(size_t) f]) + 1e-4 * hmax;
                if (hmax > 0) wh = std::max(wh, d / hmax);
            }
            if (!hok && bad_h.fetch_add(1) == 0)
                fail(std::string(name) + ": H row " + std::to_string(row) + " (expert " + std::to_string(e) + ") off its reference");
            // H's FP4 rounding, its token scale at the row's tile position, and the down product on it
            for (int f = 0; f < FF; ++f) hrow[(size_t) f] = bf16(h[f]);
            A4 hq = round_row(hrow.data(), FF, false);
            const size_t pos = (size_t) r16.tile_off[(size_t) e] * fp4::kTileTokens + (size_t) (row - r0);
            if (!same_bits(hq.g, r16.gsh[pos]) && bad_s.fetch_add(1) == 0)
                fail(std::string(name) + ": H token scale of row " + std::to_string(row) + " differs from the CPU rounding");
            {   // the values the down product used: one term the CPU rounding's, two terms close to H
                const std::vector<float> q = tile_values(r16.a4h.data(), pos, r16.th);
                if ((r16.th == 1 ? !std::equal(q.begin(), q.end(), hq.q.begin()) : block_error(hrow.data(), q, hq.g) > 0.05) && bad_s.fetch_add(1) == 0)
                    fail(std::string(name) + ": H planes of row " + std::to_string(row) + (r16.th == 1 ? " differ from the CPU rounding" : " are off H"));
                hq.q = q;
                hq.q1 = tile_values(r16.a4h.data(), pos, r16.th, 1);
            }
            double dmax = 0, e2 = 0, q2 = 0;
            for (int n = 0; n < N; ++n) {
                const float* w = wd.data() + (size_t) n * FF;
                double a = 0;
                for (int f = 0; f < FF; ++f) a += (double) w[f] * hq.q[(size_t) f];
                for (int f = 0; f < FF && sd >= 0; ++f) a += (double) fd[(size_t) n * FF + (size_t) f] * hq.q1[(size_t) f];
                ref[(size_t) n] = a * hq.g;
                dmax = std::max(dmax, std::fabs(ref[(size_t) n]));
            }
            bool dok = true;
            const uint16_t* o16 = r16.out16.data() + (size_t) row * N;
            for (int n = 0; n < N; ++n) {
                const double rv = ref[(size_t) n];
                if (r32) {
                    const float v = r32->out32[(size_t) row * N + (size_t) n];
                    const double d = (double) v - rv;
                    e2 += d * d;
                    q2 += rv * rv;
                    dok = dok && std::isfinite(v) && std::fabs(d) <= 1e-3 * dmax;
                    if (to_bf16(v) != o16[n] && bad_b.fetch_add(1) == 0)
                        fail(std::string(name) + ": BF16 output row " + std::to_string(row) + " is not the FP32 row rounded");
                } else {
                    const double d = std::fabs((double) bf16(o16[n]) - rv);
                    dok = dok && std::isfinite(bf16(o16[n])) && d <= (0.00390625 + 1e-5) * std::fabs(rv) + 1e-3 * dmax;
                    if (dmax > 0) wdn = std::max(wdn, d / dmax);
                }
            }
            if (r32 && q2 > 0) {
                const double rel = std::sqrt(e2 / q2);
                wdn = std::max(wdn, rel);
                dok = dok && rel <= 1e-4;
            }
            if (!dok && bad_d.fetch_add(1) == 0)
                fail(std::string(name) + ": output row " + std::to_string(row) + " (expert " + std::to_string(e) + ") off its reference");
        }
        std::lock_guard<std::mutex> lk(mu);
        worst_h = std::max(worst_h, wh);
        worst_d = std::max(worst_d, wdn);
    });
    const bool ok = bad_h == 0 && bad_s == 0 && bad_d == 0 && bad_b == 0;
    std::printf("  %s: %lld rows: H worst |d| / row max %.2e; H scales bitwise; output %s %.2e%s -> %s\n", name,
                (long long) checked.load(), worst_h, r32 ? "FP32 worst row rel RMS" : "BF16 worst |d| / row max", worst_d,
                r32 ? ", BF16 rows the FP32 rows rounded" : "", ok ? "ok" : "FAIL");
}

void check_zero_and_guard(const char* name, const Routing& R, const Run& r) {
    bool zero = true;
    for (int64_t row = 0; row < R.rows(); ++row) {
        if (R.ids[(size_t) row] != 0) continue;
        for (int f = 0; f < FF; ++f) zero = zero && bf16(r.h[(size_t) row * FF + (size_t) f]) == 0.0f;
        for (int n = 0; n < N; ++n)
            zero = zero && (r.out16.empty() ? r.out32[(size_t) row * N + (size_t) n] == 0.0f
                                            : bf16(r.out16[(size_t) row * N + (size_t) n]) == 0.0f);
    }
    if (!zero) fail(std::string(name) + ": the zero token's rows are not zero");
    if (!r.guard_ok) fail(std::string(name) + ": a write past the last row");
    std::printf("  %s: zero token's rows zero, nothing past the last row -> %s\n", name, zero && r.guard_ok ? "ok" : "FAIL");
}

// every (expert, token) row of A against the same row of B: H and output bitwise
void check_moved(const Routing& A, const Run& ra, const Routing& B, const Run& rb) {
    int64_t n = 0, bad = 0;
    for (int e = 0; e < E; ++e) {
        std::vector<int32_t> at((size_t) A.T, -1);
        for (int32_t row = B.bounds[(size_t) e]; row < B.bounds[(size_t) e + 1]; ++row) at[(size_t) B.ids[(size_t) row]] = row;
        for (int32_t row = A.bounds[(size_t) e]; row < A.bounds[(size_t) e + 1]; ++row) {
            const int32_t other = at[(size_t) A.ids[(size_t) row]];
            ++n;
            const bool same = other >= 0 &&
                              std::memcmp(&ra.h[(size_t) row * FF], &rb.h[(size_t) other * FF], FF * 2) == 0 &&
                              std::memcmp(&ra.out16[(size_t) row * N], &rb.out16[(size_t) other * N], N * 2) == 0;
            if (!same && bad++ == 0) fail("moved: expert " + std::to_string(e) + " row " + std::to_string(row) + " differs under the second routing");
        }
    }
    std::printf("  moved: %lld rows in other blocks and neighbours, H and output bitwise -> %s\n", (long long) n,
                bad ? "FAIL" : "ok");
}

void print_hash(const char* name, const Run& r) {
    const uint64_t out = r.out16.empty() ? fnv(r.out32.data(), r.out32.size() * 4) : fnv(r.out16.data(), r.out16.size() * 2);
    std::printf("hash %s H %016llx out %016llx\n", name, (unsigned long long) fnv(r.h.data(), r.h.size() * 2),
                (unsigned long long) out);
}

// quantize_tokens_f16 against quantize_tokens over the same values
void check_f16(int T, std::mt19937& rng) {
    std::vector<uint16_t> h((size_t) T * N);
    std::vector<float> x((size_t) T * N);
    for (size_t i = 0; i < h.size(); ++i) {   // every normal and subnormal FP16 value below 2^12
        const uint32_t e = rng() % 27u, m = rng() % 1024u, sg = rng() & 1u;
        h[i] = (uint16_t) (sg << 15 | e << 10 | m);
        const float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp(1.0f + (float) m / 1024.0f, (int) e - 15);
        x[i] = sg ? -v : v;
    }
    Dev dh(h.size() * 2), dx(x.size() * 4), gs(2 * (size_t) T * 4);
    up(dh, h);
    up(dx, x);
    for (const bool two : {false, true}) {
        const size_t n = fp4::token_bytes(T, two ? 2 * N : N);
        Dev a(n), b(n);
        fp4::quantize_tokens(dx.as<float>(), T, N, N, a.p, gs.as<float>(), nullptr, two);
        fp4::quantize_tokens_f16(dh.as<uint16_t>(), T, N, N, b.p, gs.as<float>() + T, nullptr, two);
        ck(cudaDeviceSynchronize(), "f16");
        const auto pa = down<uint8_t>(a, n), pb = down<uint8_t>(b, n);
        const auto g = down<float>(gs, 2 * (size_t) T);
        const bool ok = pa == pb && std::memcmp(g.data(), g.data() + T, (size_t) T * 4) == 0;
        if (!ok) fail("FP16 token rows give other planes than the same FP32 rows");
        std::printf("  f16: %d tokens, %d term(s), the planes of the FP32 rows -> %s\n", T, two ? 2 : 1, ok ? "ok" : "FAIL");
    }
}

// rows of experts without a slot against the run without fields: H where gate/up have none, the output where neither product has
void check_plain(const char* name, const Routing& R, const Fields& F, const Run& with, const Run& without) {
    int64_t nh = 0, no = 0, bad = 0, moved = 0;
    for (int e = 0; e < E; ++e)
        for (int32_t row = R.bounds[(size_t) e]; row < R.bounds[(size_t) e + 1]; ++row) {
            const bool h = std::memcmp(&with.h[(size_t) row * FF], &without.h[(size_t) row * FF], FF * 2) == 0;
            const bool o = std::memcmp(&with.out16[(size_t) row * N], &without.out16[(size_t) row * N], N * 2) == 0;
            if (F.slot[(size_t) e] >= 0) { moved += !h; continue; }
            ++nh;
            if (!h && bad++ == 0) fail(std::string(name) + ": H of expert " + std::to_string(e) + ", which has no second term, changed");
            if (F.slot[(size_t) (E + e)] >= 0) continue;
            ++no;
            if (!o && bad++ == 0) fail(std::string(name) + ": output of expert " + std::to_string(e) + ", which has no second term, changed");
        }
    if (moved == 0) fail(std::string(name) + ": the fields changed nothing");
    std::printf("  %s: %lld H rows and %lld output rows of experts without a second term bitwise the run without fields -> %s\n", name, (long long) nh, (long long) no,
                bad || moved == 0 ? "FAIL" : "ok");
}

double f16_round(double v) { return (double) basalt::kernels::f32_from_f16(basalt::kernels::f16_from_f32((float) v)); }

// A decode window's plan: T rows x 8 experts, the pairs grouped by expert in row order
struct Window {
    int T = 0;
    std::vector<int> expert;   // of each group
    std::vector<int32_t> start, dst, tok;
};
Window make_window(int T, std::mt19937& rng) {
    Window w;
    w.T = T;
    std::vector<std::vector<int>> of((size_t) E);
    const int pool = T > 2 ? 24 : E;   // few experts in the wider windows: groups of several rows
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick((size_t) pool);
        for (int i = 0; i < pool; ++i) pick[(size_t) i] = pool == E ? i : i * 10 + 3;
        for (int k = 0; k < TOPK; ++k) {
            std::swap(pick[(size_t) k], pick[(size_t) k + rng() % (size_t) (pool - k)]);
            of[(size_t) pick[(size_t) k]].push_back(t * TOPK + k);
        }
    }
    w.start.push_back(0);
    for (int e = 0; e < E; ++e) {
        if (of[(size_t) e].empty()) continue;
        w.expert.push_back(e);
        for (int p : of[(size_t) e]) { w.dst.push_back(p); w.tok.push_back(p / TOPK); }
        w.start.push_back((int32_t) w.dst.size());
    }
    return w;
}
std::vector<float> run_tiles(const Window& w, const Dev& x, const DevExperts& X, const rs::Rest* rest, int form, std::vector<uint16_t>* h_out, int reps = 0, float* us = nullptr) {
    const int pairs = w.T * TOPK, ng = (int) w.expert.size();
    basalt::kernels::NativeExpertLayout L;
    L.gu_type = L.d_type = L.up_type = 40;
    L.n_embd = N; L.n_ff = FF; L.gu_row = L.up_row = GU_ROW; L.d_row = D_ROW;
    L.up_off = (size_t) ((uintptr_t) X.up.p - (uintptr_t) X.gate.p);
    L.down_off = (size_t) ((uintptr_t) X.down.p - (uintptr_t) X.gate.p);
    L.bytes = 3 * (size_t) FF * GU_ROW;
    L.g_base = (uint64_t) (uintptr_t) X.gate.p;
    L.g_stride = (uint64_t) FF * GU_ROW;
    L.nv_scale = X.scale.as<float>();
    std::vector<unsigned long long> ptr;
    for (int e : w.expert) ptr.push_back(L.g_base + (uint64_t) e * L.g_stride);
    Dev dp(ptr.size() * 8), ds(w.start.size() * 4), dd(w.dst.size() * 4), dt(w.tok.size() * 4), dn(4), xh((size_t) w.T * N * 2), h((size_t) pairs * FF * 2),
        y((size_t) pairs * N * 4);
    up(dp, ptr); up(ds, w.start); up(dd, w.dst); up(dt, w.tok); up(dn, std::vector<int32_t>{ng});
    moe::Experts ex;
    ex.n_expert = E; ex.hidden = N; ex.ff = FF; ex.type = 40; ex.layout = &L; ex.rest = rest;
    moe::TilePlan p;
    p.ptr = dp.as<unsigned long long>(); p.start = ds.as<int32_t>(); p.n_groups = dn.as<int32_t>(); p.dst = dd.as<int32_t>(); p.tok = dt.as<int32_t>(); p.pairs = pairs;
    ck(cudaMemset(y.p, 0xA5, (size_t) pairs * N * 4), "memset y");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    const auto go = [&] {
        moe::gate_up_tile(ex, p, x.as<float>(), w.T, xh.as<uint16_t>(), h.as<uint16_t>(), s, form);
        moe::down_tile(ex, p, h.as<uint16_t>(), y.as<float>(), s, form);
    };
    go();
    ck(cudaStreamSynchronize(s), "tiles");
    if (reps > 0) {
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        ck(cudaEventRecord(e0, s), "record");
        for (int i = 0; i < reps; ++i) go();
        ck(cudaEventRecord(e1, s), "record");
        ck(cudaEventSynchronize(e1), "timed tiles");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        *us = 1e3f * ms / (float) reps;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    ck(cudaStreamDestroy(s), "stream");
    if (h_out != nullptr) *h_out = down<uint16_t>(h, (size_t) pairs * FF);
    return down<float>(y, (size_t) pairs * N);
}
void check_tiles(const Experts& X, const DevExperts& dX, const Fields& F, const DevFields& dF, std::mt19937& rng) {
    for (const int T : {1, 2, 3, 6, 8}) {
        const Window w = make_window(T, rng);
        std::vector<float> x((size_t) T * N);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        for (auto& v : x) v = nd(rng);
        Dev dx(x.size() * 4);
        up(dx, x);
        std::vector<uint16_t> h0, h1;
        const std::vector<float> y0 = run_tiles(w, dx, dX, nullptr, 0, &h0), y1 = run_tiles(w, dx, dX, &dF.r, 0, &h1);
        for (int form = 1; form < 3; ++form) {
            std::vector<uint16_t> h;
            const std::vector<float> y = run_tiles(w, dx, dX, &dF.r, form, &h);
            if (std::memcmp(y.data(), y1.data(), y.size() * 4) != 0 || h != h1) fail("tiles: form " + std::to_string(form) + " gives other bits at " + std::to_string(T) + " rows");
        }
        std::atomic<int> bad{0}, plain{0}, moved{0};
        double worst[2] = {0, 0};
        std::mutex mu;
        parallel((int) w.expert.size(), [&](int g) {
            const int e = w.expert[(size_t) g], sg = F.slot[(size_t) e], sd = F.slot[(size_t) (E + e)];
            std::vector<float> wgu((size_t) 2 * FF * N), wd((size_t) N * FF), add((size_t) N);
            const auto rows = [&](bool with) {
                for (int o = 0; o < 2 * FF; ++o) {
                    const uint8_t* b = (o < FF ? X.gate : X.up).data() + ((size_t) e * FF + (size_t) (o % FF)) * GU_ROW;
                    nvfp4_row(b, wgu.data() + (size_t) o * N, N);
                    if (!with || sg < 0) continue;
                    fields_row(b, (o < FF ? F.gate : F.up).data() + (size_t) sg * FW + (size_t) (o % FF) * (N / 16), add.data(), N, false);
                    for (int k = 0; k < N; ++k) wgu[(size_t) o * N + (size_t) k] += add[(size_t) k];
                }
                for (int o = 0; o < N; ++o) {
                    const uint8_t* b = X.down.data() + ((size_t) e * N + (size_t) o) * D_ROW;
                    nvfp4_row(b, wd.data() + (size_t) o * FF, FF);
                    if (!with || sd < 0) continue;
                    fields_row(b, F.down.data() + (size_t) sd * FW + (size_t) o * (FF / 16), add.data(), FF, false);
                    for (int k = 0; k < FF; ++k) wd[(size_t) o * FF + (size_t) k] += add[(size_t) k];
                }
            };
            for (int with = 0; with < 2; ++with) {
                rows(with != 0);
                const std::vector<float>& y = with ? y1 : y0;
                const float* sc = X.scale.data() + (size_t) e * 4;
                for (int32_t i = w.start[(size_t) g]; i < w.start[(size_t) g + 1]; ++i) {
                    const float* xr = x.data() + (size_t) w.tok[(size_t) i] * N;
                    std::vector<double> hv((size_t) FF);
                    for (int f = 0; f < FF; ++f) {
                        double a = 0, u = 0;
                        for (int k = 0; k < N; ++k) {
                            const double xv = f16_round(xr[k]);
                            a += (double) wgu[(size_t) f * N + (size_t) k] * xv;
                            u += (double) wgu[(size_t) (FF + f) * N + (size_t) k] * xv;
                        }
                        a *= sc[0];
                        u *= sc[1];
                        hv[(size_t) f] = f16_round(a / (1.0 + std::exp(-a)) * u);
                    }
                    double e2 = 0, q2 = 0;
                    const float* yr = y.data() + (size_t) w.dst[(size_t) i] * N;
                    for (int c = 0; c < N; ++c) {
                        double v = 0;
                        for (int k = 0; k < FF; ++k) v += (double) wd[(size_t) c * FF + (size_t) k] * hv[(size_t) k];
                        v *= sc[2];
                        e2 += (v - yr[c]) * (v - yr[c]);
                        q2 += v * v;
                    }
                    const double rel = q2 > 0 ? std::sqrt(e2 / q2) : std::sqrt(e2);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        worst[with] = std::max(worst[with], rel);
                    }
                    if (!(rel <= 2e-4) && bad.fetch_add(1) == 0)
                        fail("tiles: expert " + std::to_string(e) + (with ? " with fields" : " without fields") + " off by " + std::to_string(rel) + " at " + std::to_string(T) + " rows");
                    if (with) {
                        const bool same = std::memcmp(yr, y0.data() + (size_t) w.dst[(size_t) i] * N, N * 4) == 0;
                        if (sg < 0 && sd < 0) {
                            ++plain;
                            if (!same && bad.fetch_add(1) == 0) fail("tiles: expert " + std::to_string(e) + ", which has no second term, changed");
                        } else if (!same) ++moved;
                    }
                }
            }
        });
        if (moved == 0) fail("tiles: the fields changed nothing");
        std::printf("tiles: %d rows, %zu experts: worst rel RMS %.2e without fields, %.2e with; %d pairs without a second term bitwise the same; forms 0-2 the same bits -> %s\n", T,
                    w.expert.size(), worst[0], worst[1], plain.load(), bad.load() || moved == 0 ? "FAIL" : "ok");
    }
}

#include "test-fle-basalt-fp4-kq.inc"   // Q4_K / Q5_K experts

}  // namespace

int main(int argc, char** argv) {
    check_codes();   // no GPU needed
    if (argc > 1 && std::strcmp(argv[1], "--codes") == 0) return failures ? 1 : 0;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const bool kq = argc > 1 && std::strcmp(argv[1], "--kq") == 0, kq_bench = argc > 1 && std::strcmp(argv[1], "--kq-bench") == 0;
    if (kq || kq_bench) {
        std::mt19937 rng(5);
        try {
            if (kq) check_kq(rng); else bench_kq(rng);
        } catch (const std::exception& e) {
            fail(std::string("exception: ") + e.what());
        }
        std::printf("test-fle-basalt-fp4: K-quant part: %s\n", failures ? "FAILED" : "all ok");
        return failures ? 1 : 0;
    }
    try {
        const Experts X = make_experts(7);
        const DevExperts dX(X);
        const Fields F = make_fields(X, 11);
        const DevFields dF(F);
        fp4::warm();
        std::mt19937 rng(5);
        const struct { const char* name; bool x2, h2; } acts[] = {{"4 bit", false, false}, {"8 bit", true, true}, {"8 bit gate/up, 4 bit down", true, false}, {"4 bit gate/up, 8 bit down", false, true}};
        if (bench) {
            for (const int T : {4096, 8256}) {
                const Routing R = read_routing(T, rng);
                const std::vector<float> x = make_tokens(T, rng);
                Dev dx(x.size() * 4);
                up(dx, x);
                rs::Rest down_only = dF.r;
                down_only.data[0] = down_only.data[1] = nullptr;
                const rs::Rest* const v[3] = {nullptr, &down_only, &dF.r};   // none; down of 3/4 of the experts; gate and up of 2/3 of them too
                const char* const vn[3] = {"one weight term", "second term in down", "second term in gate, up, down"};
                for (const auto& a : acts)
                    for (int k = 0; k < 3; ++k) {
                        const Run r = run_layer(R, dx, dX, true, a.x2, a.h2, 20, v[k]);
                        std::printf("bench: %d tokens x top %d over %d experts, activations %s, %s: %.1f us a layer, %.2f ms per 1000 tokens over 40 layers\n", T, TOPK, E, a.name,
                                    vn[k], r.us, r.us * 40.0 / 1e3 * 1000.0 / T);
                    }
            }
            for (const int T : {1, 4, 6, 8}) {   // the decode tiles, a window's experts drawn from all 256
                Window w;
                w.T = T;
                std::vector<std::vector<int>> of((size_t) E);
                for (int t = 0; t < T; ++t) {
                    const Window one = make_window(1, rng);
                    for (size_t k = 0; k < one.expert.size(); ++k) of[(size_t) one.expert[k]].push_back(t * TOPK + (int) k);
                }
                w.start.push_back(0);
                for (int e = 0; e < E; ++e) {
                    if (of[(size_t) e].empty()) continue;
                    w.expert.push_back(e);
                    for (int p : of[(size_t) e]) { w.dst.push_back(p); w.tok.push_back(p / TOPK); }
                    w.start.push_back((int32_t) w.dst.size());
                }
                const std::vector<float> x = make_tokens(8, rng);
                Dev dx(x.size() * 4);
                up(dx, x);
                rs::Rest down_only = dF.r;
                down_only.data[0] = down_only.data[1] = nullptr;
                const rs::Rest* const v[3] = {nullptr, &down_only, &dF.r};
                const char* const vn[3] = {"one weight term", "second term in down", "second term in gate, up, down"};
                for (int form = 0; form < 3; ++form)
                    for (int k = 0; k < 3; ++k) {
                        float us = 0;
                        (void) run_tiles(w, dx, dX, v[k], form, nullptr, 200, &us);
                        std::printf("bench: decode tiles, %d rows, %zu experts, form %d, %s: %.1f us a layer (plain launches)\n", T, w.expert.size(), form, vn[k], us);
                    }
            }
            return 0;
        }
        const int TE = 1200, TR = 8256;
        const std::vector<float> xe = make_tokens(TE, rng);
        Dev dxe(xe.size() * 4);
        up(dxe, xe);
        const auto lists = edge_lists(TE, rng);
        const Routing ea = from_lists(TE, lists), eb = from_lists(TE, moved(lists));
        for (const auto& a : acts) {
            std::printf("edges: %d tokens, named expert counts, activations %s\n", TE, a.name);
            const Run a16 = run_layer(ea, dxe, dX, true, a.x2, a.h2), a32 = run_layer(ea, dxe, dX, false, a.x2, a.h2);
            check_plan("edges", ea, a16);
            const std::vector<A4> te = check_tokens("edges", ea, xe, a16);
            if (std::memcmp(a16.h.data(), a32.h.data(), a16.h.size() * 2) != 0) fail("edges: H differs between the BF16 and FP32 output runs");
            check_products("edges", ea, te, X, a16, &a32, a.x2 || a.h2);   // 4 bit: every row
            check_zero_and_guard("edges BF16", ea, a16);
            check_zero_and_guard("edges FP32", ea, a32);
            check_moved(ea, a16, eb, run_layer(eb, dxe, dX, true, a.x2, a.h2));
            print_hash("edges", a16);
            const Run f16 = run_layer(ea, dxe, dX, true, a.x2, a.h2, 0, &dF.r), f32 = run_layer(ea, dxe, dX, false, a.x2, a.h2, 0, &dF.r);
            if (std::memcmp(f16.h.data(), f32.h.data(), f16.h.size() * 2) != 0) fail("edges, two weight terms: H differs between the BF16 and FP32 output runs");
            check_products("edges, two weight terms", ea, te, X, f16, &f32, true, &F);
            check_plain("edges, two weight terms", ea, F, f16, a16);
            check_zero_and_guard("edges, two weight terms", ea, f16);
            check_moved(ea, f16, eb, run_layer(eb, dxe, dX, true, a.x2, a.h2, 0, &dF.r));
        }
        const Routing read = read_routing(TR, rng);
        const std::vector<float> xr = make_tokens(TR, rng);
        Dev dxr(xr.size() * 4);
        up(dxr, xr);
        std::printf("read: %d tokens x top %d, %lld rows, sampled rows\n", TR, TOPK, (long long) read.rows());
        const Run r16 = run_layer(read, dxr, dX, true, false, false);
        check_plan("read", read, r16);
        const std::vector<A4> tr = check_tokens("read", read, xr, r16);
        check_products("read", read, tr, X, r16, nullptr, true);
        check_zero_and_guard("read", read, r16);
        const Run rf = run_layer(read, dxr, dX, true, true, false, 0, &dF.r);
        const std::vector<A4> tf = check_tokens("read, two weight terms", read, xr, rf);
        check_products("read, two weight terms, 8 bit into gate/up", read, tf, X, rf, nullptr, true, &F);
        check_f16(512, rng);
        check_tiles(X, dX, F, dF, rng);
        check_kq(rng);
    } catch (const std::exception& e) {
        fail(std::string("exception: ") + e.what());
    }
    if (failures) {
        std::printf("test-fle-basalt-fp4: %d failures\n", failures);
        return 1;
    }
    std::printf("test-fle-basalt-fp4: all ok\n");
    return 0;
}
