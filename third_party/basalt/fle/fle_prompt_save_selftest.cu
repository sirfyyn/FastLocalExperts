// fle_prompt_save_selftest.cu - FLE code (MIT like the rest of FLE): the kernels and slices of "no cuts for checkpoints" (FLE 2.2, FLE_PROMPT_SCHNITTFREI) and of the BF16 prompt
// rows against what they replace, on synthetic rows (no model; any CUDA device of compute capability 12.0).  Built with LLAMA_BUILD_TESTS only; tests/test-fle-basalt-save.cpp
// calls fle_basalt_save_selftest through dlsym.
//
//   state rows     state_row_gdn / state_row_ple (the write-back's layouts, now into buffers of the chain) against host loops, both layouts, bit for bit
//   slices         gdn_recurrence_bf16 in slices over one chunk's buffers (gdn_half with states to save) against separate calls over copies of the same rows (a prompt cut there):
//                  state and conv history after every slice, int8 rows and their scales, FP16 rows, bit for bit; all of them have to be numbers.  And how far one uncut call is
//                  from them (summation order): less than 2 %
//   BF16 rows      prompt_rows16_broadcast against gr_broadcast, prompt_rows16_widen against the host, bit for bit
//   rounding       the host's rounding of FLE_BASALT_ROWS_BF16 (src/fle-basalt-shadow.cpp round_bf16, repeated here) against to_bf16, bit for bit
#include "fle_prompt.h"

#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace K = basalt::kernels;
namespace PF = basalt::prefill;
constexpr int N = 2048, D = 8192, HV = 32, C = 8192, ZV = 4096, S = 128;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CK(x) ck((x), #x)

struct Mem {
    std::vector<void*> v;
    ~Mem() { for (void* p : v) cudaFree(p); }
    template <class X> X* get(size_t n) {
        void* p = nullptr;
        CK(cudaMalloc(&p, n * sizeof(X) + 256));
        CK(cudaMemset(p, 0, n * sizeof(X) + 256));
        CK(cudaDeviceSynchronize());   // the default stream's work does not order itself before the test's own stream
        v.push_back(p);
        return (X*) p;
    }
};
template <class X> std::vector<X> down(const X* p, size_t n) {
    std::vector<X> h(n);
    CK(cudaMemcpy(h.data(), p, n * sizeof(X), cudaMemcpyDeviceToHost));
    return h;
}
template <class X> void up(X* p, const std::vector<X>& h) {
    CK(cudaMemcpy(p, h.data(), h.size() * sizeof(X), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());   // (a pageable copy may return before its last part has reached the device)
}
uint16_t bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float wide(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::vector<float> rnd(size_t n, float sd, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}
std::vector<uint16_t> rnd16(size_t n, float sd, uint32_t seed) {
    const std::vector<float> f = rnd(n, sd, seed);
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = bf(f[i]);
    return v;
}
int bad_total = 0;
template <class X> void same(const char* what, const std::vector<X>& a, const std::vector<X>& b) {
    size_t ne = a.size() == b.size() ? 0 : a.size() + b.size();
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) ne += std::memcmp(&a[i], &b[i], sizeof(X)) != 0;
    std::printf("  %-64s %s", what, ne == 0 ? "same bits\n" : "DIFFERENT: ");
    if (ne != 0) std::printf("%zu of %zu values\n", ne, a.size());
    bad_total += ne != 0;
}
// what is compared bit for bit has to be numbers, and not only zeros: NaN against NaN has the same bits too
template <class X, class F> void numbers(const char* what, const std::vector<X>& a, F value) {
    size_t none = 0, zero = 0;
    for (const X& x : a) {
        const float v = value(x);
        none += !std::isfinite(v);
        zero += v == 0.0f;
    }
    if (none == 0 && zero * 2 < a.size()) return;
    std::printf("  %-64s NO TEST: %zu of %zu values are no numbers, %zu are zero\n", what, none, a.size(), zero);
    ++bad_total;
}
double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double d2 = 0, r2 = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d2 += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
        r2 += (double) a[i] * a[i];
    }
    return std::sqrt(d2 / std::max(r2, 1e-30));
}

void test_state_rows(cudaStream_t st) {
    Mem m;
    const std::vector<float> h = rnd(fle_basalt::kRowS + fle_basalt::kRowR, 1.0f, 1);   // [r][h][c], then [C][3]
    float* a = m.get<float>(h.size());
    up(a, h);
    std::vector<float> rs(fle_basalt::kRowS), rr0(h.begin() + fle_basalt::kRowS, h.end()), rr1(fle_basalt::kRowR);
    for (int r = 0; r < S; ++r)
        for (int v = 0; v < HV; ++v)
            for (int c = 0; c < S; ++c) rs[(size_t) v * S * S + (size_t) c * S + r] = h[(size_t) r * HV * S + (size_t) v * S + c];
    for (int c = 0; c < C; ++c)
        for (int t = 0; t < 3; ++t) rr1[(size_t) t * C + c] = rr0[(size_t) c * 3 + t];
    for (int replay = 0; replay < 2; ++replay) {
        float *s = m.get<float>(fle_basalt::kRowS), *r = m.get<float>(fle_basalt::kRowR);
        fle_basalt::state_row_gdn(a, s, r, replay != 0, st);
        CK(cudaStreamSynchronize(st));
        same(replay ? "GDN state row (replay layout)" : "GDN state row", rs, down(s, fle_basalt::kRowS));
        same(replay ? "conv history row (replay layout)" : "conv history row", replay ? rr1 : rr0, down(r, fle_basalt::kRowR));
    }
    const std::vector<float> p = rnd(fle_basalt::kRowPle, 1.0f, 2);
    std::vector<float> p1(p.size());
    for (int c = 0; c < D; ++c)
        for (int t = 0; t < 9; ++t) p1[(size_t) t * D + c] = p[(size_t) c * 9 + t];
    float *pa = m.get<float>(p.size()), *po = m.get<float>(p.size());
    up(pa, p);
    for (int replay = 0; replay < 2; ++replay) {
        fle_basalt::state_row_ple(pa, po, replay != 0, st);
        CK(cudaStreamSynchronize(st));
        same(replay ? "PLE history row (replay layout)" : "PLE history row", replay ? p1 : p, down(po, p.size()));
    }
}

void test_slices(cudaStream_t st, int64_t T, const std::vector<int64_t>& cuts, bool i8) {
    Mem m;
    uint16_t *qkv = m.get<uint16_t>((size_t) T * C), *z = m.get<uint16_t>((size_t) T * ZV);
    float *gate = m.get<float>((size_t) T * HV), *beta = m.get<float>((size_t) T * HV), *conv_w = m.get<float>((size_t) C * 4), *gamma = m.get<float>(S);
    up(qkv, rnd16((size_t) T * C, 1.0f, 11));
    up(z, rnd16((size_t) T * ZV, 1.0f, 12));
    {
        std::mt19937 g(13);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        std::vector<float> ga((size_t) T * HV), be((size_t) T * HV), w((size_t) C * 4), gm(S);
        for (float& x : ga) { const float v = u(g); x = -(0.0005f + 0.35f * v * v * v); }   // the kernels take log decays (softplus * ssm_a, ssm_a < 0): above 0 the state overflows
        for (float& x : be) x = u(g);
        for (float& x : w) x = 0.5f * u(g);
        for (float& x : gm) x = 0.5f + u(g);
        up(gate, ga); up(beta, be); up(conv_w, w); up(gamma, gm);
    }
    const size_t SF = fle_basalt::kRowS + fle_basalt::kRowR;
    const std::vector<float> s0 = rnd(SF, 0.1f, 14);
    void* work = m.get<uint8_t>(K::gdn_work_bytes(T, HV));
    uint16_t* y = m.get<uint16_t>((size_t) T * ZV);
    struct Out { std::vector<float> state, sc; std::vector<int8_t> q; std::vector<uint16_t> yn; };
    // rows [a, b) of the inputs, results to rows [a, b) of the outputs
    float* state = m.get<float>(SF);
    int8_t* q = m.get<int8_t>((size_t) T * ZV);
    float* sc = m.get<float>((size_t) T);
    uint16_t* yn = m.get<uint16_t>((size_t) T * ZV);
    auto run = [&](const uint16_t* pq, const uint16_t* pz, const float* pg, const float* pb, int64_t n, int8_t* oq, float* os, uint16_t* oy) {
        K::gdn_recurrence_bf16(state, state + fle_basalt::kRowS, pq, conv_w, pg, pb, pz, gamma, 1e-6f, work, y, n, st, K::GdnGate::Sigmoid, nullptr, nullptr, nullptr, nullptr, HV,
                               i8 ? oq : nullptr, i8 ? os : nullptr, i8 ? nullptr : oy);
    };
    const std::string what = std::string(i8 ? "int8 rows" : "FP16 rows") + ", T = " + std::to_string(T);
    // slices over the chunk's buffers, as gdn_half with states to save
    std::vector<std::vector<float>> after;
    up(state, s0);
    std::vector<int64_t> ends = cuts;
    ends.push_back(T);
    int64_t t0 = 0;
    for (int64_t t1 : ends) {
        run(qkv + t0 * C, z + t0 * ZV, gate + t0 * HV, beta + t0 * HV, t1 - t0, q + t0 * ZV, sc + t0, yn + t0 * ZV);
        CK(cudaStreamSynchronize(st));
        after.push_back(down(state, SF));
        numbers((what + ": state after row " + std::to_string(t1)).c_str(), after.back(), [](float x) { return x; });
        t0 = t1;
    }
    const Out a{after.back(), down(sc, (size_t) T), down(q, (size_t) T * ZV), down(yn, (size_t) T * ZV)};
    if (i8) {
        numbers((what + ": codes").c_str(), a.q, [](int8_t x) { return (float) x; });
        numbers((what + ": scales").c_str(), a.sc, [](float x) { return x; });
    } else {
        numbers((what + ": rows").c_str(), a.yn, [](uint16_t x) { return (x & 0x7c00) == 0x7c00 ? INFINITY : (float) (x & 0x7fff); });   // (FP16 rows)
    }
    // the prompt cut there: every part in buffers of its own
    up(state, s0);
    Out b;
    t0 = 0;
    for (size_t k = 0; k < ends.size(); ++k) {
        const int64_t n = ends[k] - t0;
        Mem p;
        uint16_t *pq = p.get<uint16_t>((size_t) n * C), *pz = p.get<uint16_t>((size_t) n * ZV), *oy = p.get<uint16_t>((size_t) n * ZV);
        float *pg = p.get<float>((size_t) n * HV), *pb = p.get<float>((size_t) n * HV), *os = p.get<float>((size_t) n);
        int8_t* oq = p.get<int8_t>((size_t) n * ZV);
        CK(cudaMemcpy(pq, qkv + t0 * C, (size_t) n * C * 2, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(pz, z + t0 * ZV, (size_t) n * ZV * 2, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(pg, gate + t0 * HV, (size_t) n * HV * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(pb, beta + t0 * HV, (size_t) n * HV * 4, cudaMemcpyDeviceToDevice));
        CK(cudaDeviceSynchronize());
        run(pq, pz, pg, pb, n, oq, os, oy);
        CK(cudaStreamSynchronize(st));
        same((what + ": state after row " + std::to_string(ends[k])).c_str(), down(state, SF), after[k]);
        const std::vector<float> vs = down(os, (size_t) n);
        const std::vector<int8_t> vq = down(oq, (size_t) n * ZV);
        const std::vector<uint16_t> vy = down(oy, (size_t) n * ZV);
        b.sc.insert(b.sc.end(), vs.begin(), vs.end());
        b.q.insert(b.q.end(), vq.begin(), vq.end());
        b.yn.insert(b.yn.end(), vy.begin(), vy.end());
        t0 = ends[k];
    }
    if (i8) {
        same((what + ": codes").c_str(), b.q, a.q);
        same((what + ": scales").c_str(), b.sc, a.sc);
    } else {
        same((what + ": rows").c_str(), b.yn, a.yn);
    }
    up(state, s0);
    run(qkv, z, gate, beta, T, q, sc, yn);
    CK(cudaStreamSynchronize(st));
    const double r = rel(a.state, down(state, SF));   // (computed on the CPU with these gates: about 2e-3, the BF16 roundings fall on other chunks)
    std::printf("  %-64s rel. L2 %.2e%s\n", (what + ": state of one uncut call against the slices").c_str(), r, r < 0.02 ? "" : ": TOO FAR (limit 0.02)");
    bad_total += !(r < 0.02);
}

void test_rows16(cudaStream_t st, int64_t T) {
    Mem m;
    std::vector<float> e = rnd((size_t) T * N, 0.02f, 21);
    e[0] = 0.0f; e[1] = -0.0f; e[2] = 1e-40f; e[3] = 1.00390625f; e[4] = 1.01171875f;   // zeros, a subnormal, two ties
    std::vector<uint16_t> h(e.size());
    for (size_t i = 0; i < e.size(); ++i) h[i] = bf(e[i]);
    float *de = m.get<float>(e.size()), *w = m.get<float>(e.size());
    uint16_t *dh = m.get<uint16_t>(e.size()), *r0 = m.get<uint16_t>((size_t) T * D), *r1 = m.get<uint16_t>((size_t) T * D), *t16 = m.get<uint16_t>(e.size());
    up(de, e);
    up(dh, h);
    PF::to_bf16(de, t16, T * N, st);
    PF::gr_broadcast(de, r0, T, st);
    fle_basalt::prompt_rows16_broadcast(dh, r1, T, st);
    fle_basalt::prompt_rows16_widen(dh, w, T, st);
    CK(cudaStreamSynchronize(st));
    same("rounding on the host against to_bf16", down(t16, e.size()), h);
    same("BF16 rows into the residual streams against gr_broadcast", down(r0, (size_t) T * D), down(r1, (size_t) T * D));
    std::vector<float> hw(h.size());
    for (size_t i = 0; i < h.size(); ++i) hw[i] = wide(h[i]);
    same("BF16 rows widened", hw, down(w, h.size()));
}

}  // namespace

// rows: rows of the synthetic chunks (at least 64).  Returns the number of failed comparisons, -1 on an error
extern "C" __attribute__((visibility("default"))) int fle_basalt_save_selftest(int gpu, int rows) {
    try {
        bad_total = 0;
        CK(cudaSetDevice(gpu));
        basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kA3bShape;
        cudaStream_t st = nullptr;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        const int64_t T = std::max(64, rows);
        std::printf("states of checkpoints:\n");
        test_state_rows(st);
        std::printf("recurrence in slices:\n");
        for (int i8 = 0; i8 < 2; ++i8) {
            test_slices(st, T, {T - 4}, i8 != 0);                         // 4 tokens before the end
            test_slices(st, T, {1, 17, T / 2, T / 2 + 3, T - 4}, i8 != 0);   // not at multiples of 16, slices of 1 and 3 rows
        }
        std::printf("BF16 rows:\n");
        test_rows16(st, T);
        CK(cudaStreamDestroy(st));
        return bad_total;
    } catch (const std::exception& e) {
        std::printf("ERROR %s\n", e.what());
        return -1;
    }
}
