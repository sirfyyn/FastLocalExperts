// fle_prompt_slices_selftest.cu - FLE code (MIT like the rest of FLE): the prompt chain's hyper-connection slices, their walking kernels and the experts' E4M3 rows against the
// kernels they replace, on synthetic rows (no model; any CUDA device of compute capability 12.0).  Built with LLAMA_BUILD_TESTS only; tests/test-fle-basalt-slices.cpp calls
// fle_basalt_slices_selftest through dlsym.
//
//   slices          hc_read_f8, fp8_a8_gemm_f32 and gr_up_mix_f8 slice by slice (streaming reads, 64-row tiles, both walking kernels) against one call each over all rows:
//                   R, the inject logits and the mixed rows bit for bit; the write from bo, from BF16 expert rows, from E4M3 expert rows, and none
//   E4M3 rows       hc_read_f8, moe_combine8 and gr_write_rows over codes against the same values as BF16 rows (a code's value has four significant bits: BF16 holds it)
//   gr_write_rows   gr_write behind moe_combine16
//   thin products   Gemm::bf16_multi with shared tiles against a tile a matrix (FLE_BASALT_PROMPT_THIN)
//   down kernel     the codes and scale bytes run_stacked writes against a CPU rounding of the FP32 rows it writes for the same input
// With rows >= 4096 it also prints the times of old and new kernels.
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace basalt::prefill { int& thin_packed_ref(); }   // prefill/gemm.cu

namespace {

namespace K = basalt::kernels;
namespace PF = basalt::prefill;
constexpr int N = 2048, HC = 4, D = N * HC, LR = 256, KT = 8, NE = 256, FF = 512, G = 32;
constexpr float EPS = 1e-6f;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CK(x) ck((x), #x)

struct Env {
    cudaStream_t st = nullptr;
    std::vector<void*> owned;
    std::mt19937 rng{20261225};
    int bad = 0;
    ~Env() {
        for (void* p : owned) cudaFree(p);
        if (st) cudaStreamDestroy(st);
    }
    template <class X> X* dev(size_t n) {
        X* p = nullptr;
        CK(cudaMalloc((void**) &p, n * sizeof(X) + 256));
        owned.push_back(p);
        return p;
    }
    template <class X> X* up(const std::vector<X>& v) {
        X* p = dev<X>(v.size());
        CK(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(X), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        return p;
    }
    template <class X> std::vector<X> down(const X* p, size_t n) {
        std::vector<X> v(n);
        CK(cudaMemcpyAsync(v.data(), p, n * sizeof(X), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return v;
    }
    template <class X> void copy(X* d, const X* s, size_t n) { CK(cudaMemcpyAsync(d, s, n * sizeof(X), cudaMemcpyDeviceToDevice, st)); }
    std::vector<float> gauss(size_t n, float s, float mean = 0.0f) {   // (a table drawn at random places: large rows in little time)
        std::normal_distribution<float> g(mean, s);
        std::vector<float> tab(65521), v(n);
        for (float& x : tab) x = g(rng);
        for (size_t i = 0; i < n; i += 64) {
            const size_t at = rng() % (tab.size() - 64);
            for (size_t j = i; j < std::min(n, i + 64); ++j) v[j] = tab[at + j - i];
        }
        return v;
    }
    void say(bool ok, const char* fmt, ...) __attribute__((format(printf, 3, 4))) {
        va_list ap;
        va_start(ap, fmt);
        std::printf(ok ? "ok    " : "FAIL  ");
        std::vprintf(fmt, ap);
        std::printf("\n");
        va_end(ap);
        bad += ok ? 0 : 1;
    }
    template <class F> double ms(F f) {   // the best of five
        double best = 1e30;
        for (int i = 0; i < 5; ++i) {
            CK(cudaStreamSynchronize(st));
            const auto t0 = std::chrono::steady_clock::now();
            f();
            CK(cudaStreamSynchronize(st));
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        return best;
    }
};
uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16(float f) {
    const uint32_t i = bits(f);
    return (uint16_t) ((i + 0x7FFFu + ((i >> 16) & 1u)) >> 16);
}
std::vector<uint16_t> bf16(const std::vector<float>& v) {
    std::vector<uint16_t> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = bf16(v[i]);
    return o;
}
template <class X> size_t differ(const std::vector<X>& a, const std::vector<X>& b) { return a.size() != b.size() ? a.size() + 1 : (size_t) [&] {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(X)) != 0;
    return n;
}(); }
std::vector<uint8_t> codes(Env& e, size_t n) {   // every E4M3 number, no NaN
    std::vector<uint8_t> v(n);
    for (uint8_t& c : v) {
        c = (uint8_t) e.rng();
        if ((c & 0x7f) == 0x7f) c = (uint8_t) (c - 1);
    }
    return v;
}
float code_value(uint8_t c) {
    const int ex = (c >> 3) & 15, m = c & 7;
    const float v = ex == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, ex - 7);
    return c & 0x80 ? -v : v;
}
float byte_scale(uint8_t s) { return std::ldexp(1.0f, (int) s - 247); }   // basalt/prefill/fp8_rows.cuh

// one half's operands for T tokens
struct Half {
    int64_t T;
    uint16_t *R, *bo, *wi, *shared, *Dm, *ds, *us;
    float *inj, *w, *wts, *sg;
    int32_t* slot;
    uint8_t *D8, *s8, *dq, *uq;
};
Half make_half(Env& e, int64_t T) {
    Half h;
    h.T = T;
    h.R = e.up(bf16(e.gauss((size_t) T * D, 1.5f)));
    h.bo = e.up(bf16(e.gauss((size_t) T * N, 0.7f)));
    h.shared = e.up(bf16(e.gauss((size_t) T * N, 0.5f)));
    h.wi = e.up(bf16(e.gauss((size_t) HC * D, 0.02f)));
    h.w = e.up(e.gauss(D, 0.1f, 1.0f));
    h.inj = e.up(e.gauss((size_t) T * HC, 3.0f));
    h.sg = e.up(e.gauss((size_t) T, 1.0f));
    std::vector<float> wt((size_t) T * KT);
    std::vector<int32_t> sl(wt.size());
    std::uniform_real_distribution<float> u(0.01f, 1.0f);
    for (int64_t t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (int k = 0; k < KT; ++k) sum += wt[(size_t) (t * KT + k)] = u(e.rng);
        for (int k = 0; k < KT; ++k) wt[(size_t) (t * KT + k)] /= sum;
    }
    for (size_t i = 0; i < sl.size(); ++i) sl[i] = (int32_t) i;
    std::shuffle(sl.begin(), sl.end(), e.rng);
    h.wts = e.up(wt);
    h.slot = e.up(sl);
    // the experts' rows: codes, scale bytes and the same values as BF16
    const size_t rows = (size_t) T * KT;
    const std::vector<uint8_t> c = codes(e, rows * N);
    std::vector<uint8_t> s(rows * N / G);
    for (uint8_t& x : s) x = (uint8_t) (247 - 12 + (int) (e.rng() % 8));
    std::vector<uint16_t> d(rows * N);
    std::array<float, 256> val;
    for (int i = 0; i < 256; ++i) val[(size_t) i] = code_value((uint8_t) i);
    for (size_t i = 0; i < d.size(); ++i) d[i] = (uint16_t) (bits(val[c[i]] * byte_scale(s[i / G])) >> 16);
    h.D8 = e.up(c);
    h.s8 = e.up(s);
    h.Dm = e.up(d);
    h.dq = e.up(codes(e, (size_t) LR * D));
    h.uq = e.up(codes(e, (size_t) D * LR));
    h.ds = e.up(bf16(e.gauss(LR, 1e-5f, 1e-4f)));
    h.us = e.up(bf16(e.gauss(D, 1e-4f, 1e-3f)));
    return h;
}
enum Src { kNone, kBo, kRows16, kRows8 };
const char* src_name(Src s) { return s == kNone ? "no write" : s == kBo ? "bo" : s == kRows16 ? "BF16 expert rows" : "E4M3 expert rows"; }
PF::HcCombine comb(const Half& h, Src s) {
    PF::HcCombine c;
    c.slot = h.slot; c.w = h.wts; c.shared = h.shared; c.sg = h.sg; c.k = KT;
    if (s == kRows8) { c.D8 = h.D8; c.s8 = h.s8; }
    else c.Dm = h.Dm;
    return c;
}
struct Out {
    std::vector<uint16_t> R, mixed16, mixed_h;
    std::vector<float> inj, mixed;
};
struct Work {
    uint16_t *R, *m16, *mh;
    float *inj, *m32, *grs, *xs, *ls, *lo;
    uint8_t *xq, *lq;
    explicit Work(Env& e, int64_t T)
        : R(e.dev<uint16_t>((size_t) T * D)), m16(e.dev<uint16_t>((size_t) T * N)), mh(e.dev<uint16_t>((size_t) T * N)), inj(e.dev<float>((size_t) T * HC)), m32(e.dev<float>((size_t) T * N)),
          grs(e.dev<float>((size_t) T * HC)), xs(e.dev<float>((size_t) T)), ls(e.dev<float>((size_t) T)), lo(e.dev<float>((size_t) T * LR)), xq(e.dev<uint8_t>((size_t) T * D)),
          lq(e.dev<uint8_t>((size_t) T * LR)) {}
};
// the three products of a half over slices of `slice` rows (hc_slices of fle_prompt.cu); slice 0: over all rows, the kernels of before
void run_half(Env& e, const Half& h, Work& w, Src src, int64_t slice, int walk) {
    const bool sliced = slice > 0;
    const int64_t step = sliced ? slice : h.T;
    for (int64_t r = 0; r < h.T; r += step) {
        const int64_t m = std::min(step, h.T - r);
        PF::HcCombine c = comb(h, src);
        c.slot += r * KT; c.w += r * KT; c.shared += r * N; c.sg += r;
        PF::hc_read_f8(w.R + r * D, src == kBo ? h.bo + r * N : nullptr, w.inj + r * HC, h.w, h.wi, EPS, w.grs, w.xq, w.xs, m, e.st, src >= kRows16 ? &c : nullptr, sliced, (walk & 1) != 0);
        K::Fp8A8Gemm fg;
        fg.x = w.xq; fg.x_scales = w.xs; fg.w = h.dq; fg.w_scales = h.ds; fg.rows = LR; fg.k = D; fg.tokens = (int) m; fg.fine = sliced;
        K::fp8_a8_gemm_f32(fg, w.lo, e.st);
        PF::gr_up_mix_f8(w.lo, w.lq, w.ls, h.uq, h.us, w.R + r * D, w.grs, h.w, w.m32 + r * N, w.m16 + r * N, w.mh + r * N, m, e.st, (walk & 2) != 0);
    }
}
Out result(Env& e, const Half& h, Work& w, Src src, int64_t slice, int walk) {
    e.copy(w.R, h.R, (size_t) h.T * D);
    e.copy(w.inj, h.inj, (size_t) h.T * HC);
    for (uint16_t* p : {w.m16, w.mh}) CK(cudaMemsetAsync(p, 0xA5, (size_t) h.T * N * 2, e.st));
    CK(cudaMemsetAsync(w.m32, 0xA5, (size_t) h.T * N * 4, e.st));
    run_half(e, h, w, src, slice, walk);
    return {e.down(w.R, (size_t) h.T * D), e.down(w.m16, (size_t) h.T * N), e.down(w.mh, (size_t) h.T * N), e.down(w.inj, (size_t) h.T * HC), e.down(w.m32, (size_t) h.T * N)};
}
size_t differ(const Out& a, const Out& b) { return differ(a.R, b.R) + differ(a.mixed16, b.mixed16) + differ(a.mixed_h, b.mixed_h) + differ(a.inj, b.inj) + differ(a.mixed, b.mixed); }

void slices(Env& e, int64_t T, bool timing) {
    const Half h = make_half(e, T);
    Work w(e, T);
    if (!timing) {
        for (const Src src : {kNone, kBo, kRows16, kRows8}) {
            const Out ref = result(e, h, w, src == kRows8 ? kRows16 : src, 0, 0);
            size_t finite = 0;
            for (float x : ref.mixed) finite += std::isfinite(x) && x != 0.0f;
            if (finite * 10 < ref.mixed.size() * 9) e.say(false, "slices, %lld rows, %s: the reference is mostly zero or not finite", (long long) T, src_name(src));
            if (src == kRows8) e.say(differ(ref, result(e, h, w, src, 0, 0)) == 0, "read over whole chunks, %lld rows, E4M3 against the same values as BF16 rows", (long long) T);
            for (int64_t slice : {(int64_t) 0, (int64_t) 256, (int64_t) 1280})
                for (int walk = 0; walk < 4; ++walk) {
                    if (slice == 0 && walk == 0) continue;
                    if (slice > 0 && T <= slice && slice > 256) continue;
                    const size_t n = differ(ref, result(e, h, w, src, slice, walk));
                    e.say(n == 0, "half of %lld rows, %s, slices of %lld (0: none), walking kernels %d: %zu values differ", (long long) T, src_name(src), (long long) slice, walk, n);
                }
        }
        // the write on its own
        uint16_t *Ra = e.dev<uint16_t>((size_t) T * D), *Rb = e.dev<uint16_t>((size_t) T * D), *bo = e.dev<uint16_t>((size_t) T * N), *bo8 = e.dev<uint16_t>((size_t) T * N);
        const PF::HcCombine c16 = comb(h, kRows16), c8 = comb(h, kRows8);
        PF::moe_combine16(c16.Dm, c16.slot, c16.w, c16.shared, c16.sg, bo, T, KT, e.st);
        PF::moe_combine8(c8, bo8, T, e.st);
        e.say(differ(e.down(bo, (size_t) T * N), e.down(bo8, (size_t) T * N)) == 0, "the sum over E4M3 rows alone, %lld rows", (long long) T);
        e.copy(Ra, h.R, (size_t) T * D);
        PF::gr_write(Ra, bo, h.inj, T, e.st);
        const std::vector<uint16_t> want = e.down(Ra, (size_t) T * D);
        const PF::HcCombine* const cs[3] = {nullptr, &c16, &c8};
        for (int i = 0; i < 3; ++i) {
            e.copy(Rb, h.R, (size_t) T * D);
            PF::gr_write_rows(Rb, i == 0 ? bo : nullptr, h.inj, T, e.st, cs[i]);
            const size_t n = differ(want, e.down(Rb, (size_t) T * D));
            e.say(n == 0, "the write alone, %lld rows, from %s: %zu values differ", (long long) T, i == 0 ? "bo" : i == 1 ? "BF16 expert rows" : "E4M3 expert rows", n);
        }
        return;
    }
    e.copy(w.R, h.R, (size_t) T * D);
    e.copy(w.inj, h.inj, (size_t) T * HC);
    std::printf("      ms for %lld rows, read + down product + up mix (R and the write keep changing, the work does not):\n", (long long) T);
    for (const Src src : {kBo, kRows16, kRows8}) {
        std::printf("        %-17s whole chunk %.3f, walking %.3f;", src_name(src), e.ms([&] { run_half(e, h, w, src, 0, 0); }), e.ms([&] { run_half(e, h, w, src, 0, 3); }));
        for (int64_t s : {(int64_t) 640, (int64_t) 1280, (int64_t) 1920, (int64_t) 2560})
            std::printf(" slices of %lld: %.3f, walking %.3f;", (long long) s, e.ms([&] { run_half(e, h, w, src, s, 0); }), e.ms([&] { run_half(e, h, w, src, s, 3); }));
        std::printf("\n");
        PF::HcCombine c = comb(h, src);
        const auto read = [&](bool walk) { PF::hc_read_f8(w.R, src == kBo ? h.bo : nullptr, w.inj, h.w, h.wi, EPS, w.grs, w.xq, w.xs, T, e.st, src >= kRows16 ? &c : nullptr, false, walk); };
        std::printf("        %-17s read alone %.3f, walking %.3f\n", "", e.ms([&] { read(false); }), e.ms([&] { read(true); }));
    }
    const auto mix = [&](bool walk) { PF::gr_up_mix_f8(w.lo, w.lq, w.ls, h.uq, h.us, w.R, w.grs, h.w, nullptr, w.m16, w.mh, T, e.st, walk); };
    std::printf("        up mix alone %.3f, walking %.3f\n", e.ms([&] { mix(false); }), e.ms([&] { mix(true); }));
    const PF::HcCombine c16 = comb(h, kRows16);
    std::printf("        sum and write alone %.3f, in one kernel %.3f\n", e.ms([&] {
        PF::moe_combine16(c16.Dm, c16.slot, c16.w, c16.shared, c16.sg, w.m16, T, KT, e.st);
        PF::gr_write(w.R, w.m16, w.inj, T, e.st);
    }), e.ms([&] { PF::gr_write_rows(w.R, nullptr, w.inj, T, e.st, &c16); }));
}

void thin(Env& e, int64_t T, bool timing) {   // the router with the one-row gate, the GDN gate pair
    PF::Gemm g;
    std::string why;
    if (!g.init(e.st, (int64_t) 1 << 20, why)) throw std::runtime_error(why);
    const uint16_t* X = e.up(bf16(e.gauss((size_t) T * N, 1.0f)));
    int& packed = PF::thin_packed_ref();
    const int before = packed;
    for (const auto& [n0, n1] : {std::pair<int, int>{256, 1}, {32, 32}}) {
        const uint16_t *W0 = e.up(bf16(e.gauss((size_t) n0 * N, 0.05f))), *W1 = e.up(bf16(e.gauss((size_t) n1 * N, 0.05f)));
        float *a0 = e.dev<float>((size_t) T * n0), *a1 = e.dev<float>((size_t) T * n1), *b0 = e.dev<float>((size_t) T * n0), *b1 = e.dev<float>((size_t) T * n1);
        const auto run = [&](int mode, float* y0, float* y1) {
            packed = mode;
            const PF::Gemm::BF16Seg segs[2] = {{W0, y0, n0, 0}, {W1, y1, n1, 1 * (n1 == 1)}};
            g.bf16_multi(X, segs, 2, T, N);
        };
        if (timing) {
            std::printf("      ms for %lld rows, thin products %d + %d: %.3f, shared tiles %.3f\n", (long long) T, n0, n1, e.ms([&] { run(0, a0, a1); }), e.ms([&] { run(1, b0, b1); }));
            continue;
        }
        run(0, a0, a1);
        run(1, b0, b1);
        const size_t n = differ(e.down(a0, (size_t) T * n0), e.down(b0, (size_t) T * n0)) + differ(e.down(a1, (size_t) T * n1), e.down(b1, (size_t) T * n1));
        e.say(n == 0, "thin products of %lld rows, %d + %d matrix rows: %zu values differ", (long long) T, n0, n1, n);
    }
    packed = before;
}

// basalt/prefill/fp8_rows.cuh on the host: the scale byte and the codes of 32 values (nearest code, ties to the even one, saturated)
int cpu_rows8(const float* v, uint8_t* c) {
    uint32_t m = 0;
    for (int i = 0; i < G; ++i) m = std::max(m, bits(v[i]) & 0x7fffffffu);
    if (m >= 0x7f800000u) return 255;
    const int s = (int) std::min<uint32_t>((bits(from_bits(m) * (1.0f / 448.0f)) + 0x7fffffu) >> 23, 134u) + 120;
    static const std::array<float, 127> tab = [] {
        std::array<float, 127> t{};
        for (int i = 0; i < 127; ++i) t[(size_t) i] = code_value((uint8_t) i);
        return t;
    }();
    const float iv = from_bits((uint32_t) (374 - s) << 23);
    for (int i = 0; i < G; ++i) {
        const float a = std::fabs(v[i] * iv);
        int lo = (int) (std::upper_bound(tab.begin(), tab.end(), a) - tab.begin()) - 1;
        if (lo < 126) {
            const float mid = 0.5f * (tab[(size_t) lo] + tab[(size_t) lo + 1]);
            if (a > mid || (a == mid && (lo & 1))) ++lo;
        }
        c[i] = (uint8_t) (lo | (std::signbit(v[i]) ? 0x80 : 0));
    }
    return s;
}

void down_rows(Env& e, int64_t T, bool timing) {
    namespace F4 = PF::fp4;
    constexpr size_t GR = (size_t) N / 64 * 36, DR = (size_t) FF / 64 * 36;
    // experts of random NVFP4 blocks (scale bytes 0x00 .. 0x57), one of them with outputs beyond the codes' range, one with outputs that are no numbers
    const auto blocks = [&](size_t bytes) {
        std::vector<uint8_t> v(bytes);
        for (size_t o = 0; o < bytes; o += 4) {
            uint32_t r = e.rng();
            if (o % 36 == 0) for (int i = 0; i < 4; ++i) { uint8_t& b = reinterpret_cast<uint8_t*>(&r)[i]; b = (uint8_t) (b % 0x58); }
            std::memcpy(v.data() + o, &r, 4);
        }
        return v;
    };
    F4::Stacked b;
    b.n = NE; b.n_embd = N; b.ff = FF;
    b.gate = e.up(blocks((size_t) NE * FF * GR));
    b.up = e.up(blocks((size_t) NE * FF * GR));
    b.down = e.up(blocks((size_t) NE * N * DR));
    b.g_stride = b.u_stride = (size_t) FF * GR;
    b.d_stride = (size_t) N * DR;
    std::vector<float> sc((size_t) NE * 4, 0.0f);
    std::uniform_real_distribution<float> u(0.004f, 0.03f);
    for (int x = 0; x < NE; ++x) for (int i = 0; i < 3; ++i) sc[(size_t) (x * 4 + i)] = u(e.rng);
    sc[7 * 4 + 2] = 1e4f;
    sc[9 * 4 + 2] = INFINITY;
    b.scale = e.up(sc);
    const int64_t R = T * KT;
    std::vector<std::vector<int32_t>> lists(NE);
    for (int64_t t = 0; t < T; ++t)
        for (int k = 0; k < KT; ++k) lists[(size_t) ((e.rng() % 32) + 32 * k) % NE].push_back((int32_t) t);
    std::vector<int32_t> bounds(1, 0), ids;
    for (const auto& l : lists) {
        ids.insert(ids.end(), l.begin(), l.end());
        bounds.push_back((int32_t) ids.size());
    }
    b.bounds = e.up(bounds);
    b.ids = e.up(ids);
    int32_t* plan = e.dev<int32_t>((size_t) 3 * (NE + 1));
    b.tile_off = plan; b.blk_off = plan + (NE + 1); b.blk_gate = plan + 2 * (NE + 1);
    F4::plan_blocks(b.bounds, NE, plan, plan + (NE + 1), e.st, plan + 2 * (NE + 1));
    const float* x = e.up(e.gauss((size_t) T * N, 1.0f));
    void* a4x = e.dev<uint8_t>(F4::token_bytes(T, N));
    float* gsx = e.dev<float>((size_t) T);
    F4::quantize_tokens(x, T, N, N, a4x, gsx, e.st);
    b.a4x = a4x; b.gsx = gsx; b.tokens = T; b.total_rows = R;
    b.h_bf16 = e.dev<uint16_t>((size_t) R * FF);
    b.a4h = e.dev<uint8_t>(F4::a4_bytes(R, FF, NE));
    b.gsh = e.dev<float>(F4::scale_count(R, NE));
    const size_t cells = (size_t) R * N;
    if (!F4::stacked_down8(b)) { e.say(false, "down rows: this layer's kernels do not write E4M3 rows"); return; }
    if (timing) {
        uint16_t* d16 = e.dev<uint16_t>(cells);
        const auto run = [&](bool e8) {
            b.dm16 = e8 ? nullptr : d16;
            b.dm8 = e8 ? (uint8_t*) d16 : nullptr;
            b.ds8 = e8 ? (uint8_t*) d16 + cells : nullptr;
            F4::run_stacked(b, e.st);
        };
        std::printf("      ms for %lld rows, one layer's experts (gate/up, H, down): BF16 rows %.3f, E4M3 rows %.3f\n", (long long) T, e.ms([&] { run(false); }), e.ms([&] { run(true); }));
        return;
    }
    b.dm = e.dev<float>(cells + 64);
    F4::run_stacked(b, e.st);
    const std::vector<float> f = e.down(b.dm, cells);
    b.dm = nullptr;
    constexpr size_t kGuard = 4096;
    b.dm8 = e.dev<uint8_t>(cells + kGuard);
    b.ds8 = e.dev<uint8_t>(cells / G + kGuard);
    CK(cudaMemsetAsync(b.dm8, 0xA5, cells + kGuard, e.st));
    CK(cudaMemsetAsync(b.ds8, 0xA5, cells / G + kGuard, e.st));
    F4::run_stacked(b, e.st);
    const std::vector<uint8_t> c = e.down(b.dm8, cells + kGuard), s = e.down(b.ds8, cells / G + kGuard);
    size_t bad_c = 0, bad_s = 0, poison = 0, capped = 0, guard = 0;
    double err = 0, sq = 0;
    for (size_t g = 0; g < cells / G; ++g) {
        uint8_t want[G];
        const int ws = cpu_rows8(f.data() + g * G, want);
        bad_s += ws != s[g];
        if (ws == 255) { ++poison; continue; }
        capped += ws == 254;
        for (int i = 0; i < G; ++i) {
            bad_c += want[i] != c[g * G + (size_t) i];
            if (ws == 254) continue;
            const double v = f[g * G + (size_t) i], q = (double) code_value(c[g * G + (size_t) i]) * byte_scale(s[g]);
            err += (q - v) * (q - v);
            sq += v * v;
        }
    }
    for (size_t i = cells; i < c.size(); ++i) guard += c[i] != 0xA5;
    for (size_t i = cells / G; i < s.size(); ++i) guard += s[i] != 0xA5;
    e.say(bad_c == 0 && bad_s == 0 && guard == 0, "down rows of %lld tokens as E4M3: %zu codes and %zu scale bytes differ from the CPU rounding, %zu bytes written past the end", (long long) T, bad_c,
          bad_s, guard);
    std::printf("      of them %zu groups marked as no numbers, %zu at the largest scale\n", poison, capped);
    e.say(std::sqrt(err / std::max(sq, 1e-300)) < 0.04, "  relative error of the codes (RMS) %.4f, limit 0.04", std::sqrt(err / std::max(sq, 1e-300)));
}

}  // namespace

// 0: every check passed; else the number of failed checks, or -1 on an error (printed)
extern "C" __attribute__((visibility("default"))) int fle_basalt_slices_selftest(int gpu, int rows) {
    try {
        namespace q4 = basalt::models::qwen4exp;
        q4::active_shape_index_ref() = q4::kA3bShape;
        CK(cudaSetDevice(gpu));
        int bad = 0;
        const auto run = [&](auto f) {   // the buffers of one check go before the next one
            Env e;
            CK(cudaStreamCreateWithFlags(&e.st, cudaStreamNonBlocking));
            f(e);
            CK(cudaStreamSynchronize(e.st));
            bad += e.bad;
        };
        for (const int64_t T : {(int64_t) 1, (int64_t) 5, (int64_t) 129, (int64_t) 700, (int64_t) 2700}) run([&](Env& e) { slices(e, T, false); });
        for (const int64_t T : {(int64_t) 3, (int64_t) 500}) run([&](Env& e) { down_rows(e, T, false); });
        for (const int64_t T : {(int64_t) 1, (int64_t) 63, (int64_t) 700}) run([&](Env& e) { thin(e, T, false); });
        if (rows >= 4096) {
            run([&](Env& e) { slices(e, rows, true); });
            run([&](Env& e) { down_rows(e, rows, true); });
            run([&](Env& e) { thin(e, rows, true); });
        }
        return bad;
    } catch (const std::exception& x) {
        std::printf("FAIL  exception: %s\n", x.what());
        return -1;
    }
}
