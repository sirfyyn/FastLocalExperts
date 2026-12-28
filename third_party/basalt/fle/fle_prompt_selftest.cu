// fle_prompt_selftest.cu - FLE code (MIT like the rest of FLE): the prompt chain's new kernels of FLE 2.2 against the ones they replace, on synthetic rows (no model;
// any CUDA device of compute capability 12.0).  Built with LLAMA_BUILD_TESTS only; tests/test-fle-basalt-prompt.cpp calls fle_basalt_prompt_selftest through dlsym.
//
//   qsa_block_topk_part   the ids of qsa_block_topk, for contexts of one, several and more than 16 partitions, with a full and with a one-query scratch
//   qsa_block_scores_bf16 how many cells it selects differently from the 3xTF32 scorer (a report; random keys have far more near-ties than a text)
//   q_rows_f16            qsa_dec_q_post rounded to FP16; its BF16 form against the FP32 form over the same values
//   union_attn            one kernel (FP16 queries, gate and V rotation inside) against the FP32 rows and the second kernel: the same FP16 rows
//   union_attn's levers   (fle_prompt_attn.cu, Wahl) each alone and together against the kernel before them, on selections with a given overlap; times; FP64
//   kv_rows_bf16          the bytes qsa_dec_kv_post writes for the same values
//   mtp_h_rows            native_qsa_rms_norm_weighted and to_f16
//   swiglu_pair_i8        swiglu_pair_f16 and i8::quantize: the same plane
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fle_basalt_pattn {
size_t union_scratch_bytes(int64_t n_q);
void union_attn(const void* q, const void* k_cells, const void* v_cells, long long row_bytes, bool vrot, const int32_t* ids, const int32_t* steps, int64_t cap,
                int64_t n_q, int n_kv_heads, const void* q_full, bool gate_bf16, float* attn, uint16_t* out16, void* scratch, cudaStream_t st,
                int8_t* codes = nullptr, float* scales = nullptr);
void union_attn_wahl(int pair, int pack16, int group, int own, int order, int bundle, int keys);
}  // namespace fle_basalt_pattn
namespace fle_basalt_prows {
void q_rows_f16(const void* q_full, bool bf16, const float* q_norm, uint16_t* q16, int64_t pos0, int64_t T, int n_head, bool rot, float eps,
                const basalt::kernels::RopeScaling& scaling, cudaStream_t st);
void kv_rows_bf16(const uint16_t* K, const uint16_t* V, const float* k_norm, void* k_cells, void* v_cells, int64_t row_bytes, int64_t pos0, int64_t T, int64_t n_skip,
                  int n_kv, int rot, float eps, const basalt::kernels::RopeScaling& scaling, cudaStream_t st);
void mtp_h_rows(const float* const* rows, const float* gamma, uint16_t* hn16, int64_t T, float eps, cudaStream_t st);
}  // namespace fle_basalt_prows

namespace {

namespace K = basalt::kernels;
namespace PF = basalt::prefill;
constexpr int NH = 16, NKV = 2, HD = 256, IQ = 4, ID = 128, N = 2048, HC = 4;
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
    std::vector<float> gauss(size_t n, float s, float mean = 0.0f) {
        std::normal_distribution<float> g(mean, s);
        std::vector<float> v(n);
        for (float& x : v) x = g(rng);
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

K::QsaShapes shapes() {
    K::QsaShapes s;
    s.n_head = NH; s.n_head_kv = NKV; s.head_dim = HD; s.n_rot = 64; s.idx_n_head = IQ; s.idx_dim = ID; s.idx_block = 4; s.idx_top_k = 2048; s.page_size = 4;
    return s;
}
uint16_t bf16(float f) {
    uint32_t i;
    std::memcpy(&i, &f, 4);
    return (uint16_t) ((i + 0x7FFFu + ((i >> 16) & 1u)) >> 16);
}
float unbf(uint16_t h) {
    const uint32_t i = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &i, 4);
    return f;
}
template <class X> size_t differ(const std::vector<X>& a, const std::vector<X>& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}

// the selection for T rows from position pos0; returns the ids (device) and the steps
struct Sel {
    int32_t *ids = nullptr, *steps = nullptr;
};
Sel selection(Env& e, const K::QsaShapes& S, int64_t pos0, int64_t T, bool timing) {
    const int64_t cap = K::qsa_selection_width(K::kTopkMaxCells, S), blocks = (pos0 + T) / 4 + 2, cols = (blocks + 63) / 64 * 64;
    std::vector<float> pooled = e.gauss((size_t) blocks * ID, 1.0f);
    for (int64_t b = 7; b < blocks; b += 7) std::copy_n(pooled.begin() + (b - 1) * ID, ID, pooled.begin() + b * ID);   // equal keys: ties
    float *d_pooled = e.up(pooled), *d_dead = e.up(e.gauss(ID, 1.0f)), *d_q = e.up(e.gauss((size_t) T * IQ * ID, 0.1f));
    std::vector<int32_t> steps((size_t) T * K::kStepCount);
    for (int64_t t = 0; t < T; ++t) K::qsa_step_fill(steps.data() + t * K::kStepCount, pos0 + t, S);
    Sel r;
    r.steps = e.up(steps);
    const int64_t active = steps[(size_t) (T - 1) * K::kStepCount + K::kStepNBid] + 1;
    float* scores = e.dev<float>((size_t) T * cols);
    r.ids = e.dev<int32_t>((size_t) T * cap);
    int32_t* ids2 = e.dev<int32_t>((size_t) T * cap);
    const uint64_t need = std::max<uint64_t>(K::qsa_block_topk_part_scratch_bytes(T, cols), 8);
    void* cand = e.dev<uint8_t>(need);
    if (!K::qsa_block_scores_tc(d_pooled, ID, d_dead, d_q, r.steps, T, cols, S, scores, e.st, active)) throw std::runtime_error("qsa_block_scores_tc did not run");
    K::qsa_block_topk(scores, r.steps, T, cols, cap, S, r.ids, e.st, active);
    const auto wrong = [&](const int32_t* got, size_t& cells) {
        const std::vector<int32_t> a = e.down(r.ids, (size_t) T * cap), b = e.down(got, (size_t) T * cap);
        size_t rows = 0;
        cells = 0;
        for (int64_t t = 0; t < T; ++t) {
            const int w = steps[(size_t) t * K::kStepCount + K::kStepWidth];
            const int32_t *x = a.data() + t * cap, *y = b.data() + t * cap;
            rows += std::memcmp(x, y, (size_t) w * 4) != 0;
            for (int i = 0, j = 0; i < w; ++i) {
                while (j < w && y[j] < x[i]) ++j;
                cells += j >= w || y[j] != x[i];
            }
        }
        return rows;
    };
    size_t cells = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const uint64_t bytes = pass == 0 ? need : std::max<uint64_t>(need / (uint64_t) T, 8);   // the second pass: room for one query
        const bool ran = K::qsa_block_topk_part(scores, r.steps, T, cols, cap, S, ids2, cand, bytes, e.st, active);
        const size_t rows = ran ? wrong(ids2, cells) : (size_t) T;
        e.say(ran && rows == 0, "top-k, %lld rows from position %lld (%lld blocks), scratch for %s: %zu rows with other cells", (long long) T, (long long) pos0, (long long) active - 1,
              pass == 0 ? "all" : "one row", rows);
    }
    if (K::qsa_block_scores_bf16(d_pooled, ID, d_dead, d_q, r.steps, T, cols, S, scores, e.st, active)) {
        K::qsa_block_topk(scores, r.steps, T, cols, cap, S, ids2, e.st, active);
        const size_t rows = wrong(ids2, cells);
        e.say(cells * 20 <= (size_t) T * cap, "BF16 scores: %zu of %lld rows select other cells, %.3f %% of the cells (limit 5 %%)", rows, (long long) T, 100.0 * (double) cells / (double) (T * cap));
    } else {
        e.say(false, "BF16 scores did not run");
    }
    if (timing) {
        const double t0 = e.ms([&] { K::qsa_block_scores_tc(d_pooled, ID, d_dead, d_q, r.steps, T, cols, S, scores, e.st, active); });
        const double t1 = e.ms([&] { K::qsa_block_topk(scores, r.steps, T, cols, cap, S, ids2, e.st, active); });
        const double t2 = e.ms([&] { K::qsa_block_scores_bf16(d_pooled, ID, d_dead, d_q, r.steps, T, cols, S, scores, e.st, active); });
        const double t3 = e.ms([&] { K::qsa_block_topk_part(scores, r.steps, T, cols, cap, S, ids2, cand, need, e.st, active); });
        std::printf("      %lld rows at position %lld, ms: 3xTF32 scores %.3f, histogram top-k %.3f; BF16 scores %.3f, partitioned top-k %.3f\n", (long long) T, (long long) pos0, t0, t1, t2, t3);
    }
    return r;
}

void rows_and_attention(Env& e, const K::QsaShapes& S, int64_t pos0, int64_t T, int rot) {
    const Sel sel = selection(e, S, pos0, T, true);
    const int64_t cap = K::qsa_selection_width(K::kTopkMaxCells, S), row_bytes = NKV * 272, cells = pos0 + T;
    const K::RopeScaling& rs = K::rope_scaling();
    // FLE's q8_0 cells: random codes, fp16 scales
    const auto cache = [&]() {
        std::vector<uint8_t> v((size_t) (cells * row_bytes));
        std::uniform_int_distribution<int> code(-127, 127);
        std::uniform_real_distribution<float> sc(0.002f, 0.02f);
        for (size_t at = 0; at < v.size(); at += 34) {
            const uint16_t h = __half_as_ushort(__float2half_rn(sc(e.rng)));
            std::memcpy(v.data() + at, &h, 2);
            for (int i = 0; i < 32; ++i) v[at + 2 + i] = (uint8_t) (int8_t) code(e.rng);
        }
        return e.up(v);
    };
    uint8_t *kc = cache(), *vc = cache();
    float* q_norm = e.up(e.gauss(HD, 0.1f, 1.0f));
    std::vector<float> qf = e.gauss((size_t) T * NH * 2 * HD, 1.0f);
    std::vector<uint16_t> qb(qf.size());
    std::vector<float> qw(qf.size());
    for (size_t i = 0; i < qf.size(); ++i) { qb[i] = bf16(qf[i]); qw[i] = unbf(qb[i]); }
    float *d_qf = e.up(qf), *d_qw = e.up(qw);
    uint16_t* d_qb = e.up(qb);
    std::vector<int32_t> pos((size_t) T * NH);
    for (int64_t t = 0; t < T; ++t)
        for (int h = 0; h < NH; ++h) pos[(size_t) t * NH + h] = (int32_t) (pos0 + t);
    int32_t* d_pos = e.up(pos);
    const size_t nq = (size_t) T * NH * HD;
    float *qcur = e.dev<float>(nq), *attn = e.dev<float>(nq);
    uint16_t *q16 = e.dev<uint16_t>(nq), *ref16 = e.dev<uint16_t>(nq), *outa = e.dev<uint16_t>(nq), *outb = e.dev<uint16_t>(nq);
    void* tiles = e.dev<uint8_t>(fle_basalt_pattn::union_scratch_bytes(T));
    K::QsaDecQPost qp;
    qp.q_full = d_qf; qp.qcur = qcur; qp.pos_q = d_pos; qp.q_norm = q_norm; qp.eps = EPS; qp.rot = (rot & 1) != 0; qp.part = 1;
    const auto q_old = [&] { K::qsa_dec_q_post(qp, (int) T, S, rs, e.st); };
    const auto q_new = [&] { fle_basalt_prows::q_rows_f16(d_qf, false, q_norm, q16, pos0, T, NH, (rot & 1) != 0, EPS, rs, e.st); };
    q_old();
    PF::to_f16(qcur, ref16, (int64_t) nq, e.st);
    q_new();
    const std::vector<uint16_t> qa = e.down(ref16, nq);
    size_t n = differ(qa, e.down(q16, nq));
    e.say(n == 0, "q rows (rot %d): %zu of %zu FP16 values differ from qsa_dec_q_post", rot, n, nq);
    const auto a_old = [&] { fle_basalt_pattn::union_attn(qcur, kc, vc, row_bytes, (rot & 2) != 0, sel.ids, sel.steps, cap, T, NKV, d_qf, false, attn, outa, tiles, e.st); };
    const auto a_new = [&] { fle_basalt_pattn::union_attn(q16, kc, vc, row_bytes, (rot & 2) != 0, sel.ids, sel.steps, cap, T, NKV, d_qf, false, nullptr, outb, tiles, e.st); };
    a_old();
    a_new();
    n = differ(e.down(outa, nq), e.down(outb, nq));
    e.say(n == 0, "attention with the gate inside (rot %d): %zu of %zu FP16 values differ", rot, n, nq);
    std::printf("      %lld rows, ms: q rows %.3f -> %.3f, attention %.3f -> %.3f\n", (long long) T, e.ms(q_old), e.ms(q_new), e.ms(a_old), e.ms(a_new));
    // the int8 plane the attention writes against i8::quantize of its FP16 rows, a few times (the last CTA of a tile writes it: the order varies)
    {
        const int64_t W = NH * HD;
        const size_t pb = PF::i8::plane_bytes(T, W);
        uint8_t *p1 = e.dev<uint8_t>(pb), *p2 = e.dev<uint8_t>(pb);
        CK(cudaMemsetAsync(p1, 0, pb, e.st));
        PF::i8::quantize(outa, PF::i8::In::F16, T, W, W, p1, e.st);
        const std::vector<uint8_t> want = e.down(p1, pb);
        size_t worst = 0;
        for (int i = 0; i < 8; ++i) {
            CK(cudaMemsetAsync(p2, 0, pb, e.st));
            fle_basalt_pattn::union_attn(q16, kc, vc, row_bytes, (rot & 2) != 0, sel.ids, sel.steps, cap, T, NKV, d_qf, false, nullptr, outb, tiles, e.st, (int8_t*) p2,
                                         PF::i8::plane_scales(p2, T, W));
            worst = std::max(worst, differ(want, e.down(p2, pb)));
        }
        e.say(worst == 0, "the output projection's int8 rows from the attention (rot %d, 8 runs): %zu of %zu bytes differ", rot, worst, pb);
    }
    // the BF16 rows against the FP32 rows of the same values
    fle_basalt_prows::q_rows_f16(d_qw, false, q_norm, ref16, pos0, T, NH, (rot & 1) != 0, EPS, rs, e.st);
    fle_basalt_prows::q_rows_f16(d_qb, true, q_norm, q16, pos0, T, NH, (rot & 1) != 0, EPS, rs, e.st);
    n = differ(e.down(ref16, nq), e.down(q16, nq));
    e.say(n == 0, "q rows from BF16 (rot %d): %zu differ", rot, n);
    fle_basalt_pattn::union_attn(ref16, kc, vc, row_bytes, (rot & 2) != 0, sel.ids, sel.steps, cap, T, NKV, d_qw, false, nullptr, outa, tiles, e.st);
    fle_basalt_pattn::union_attn(q16, kc, vc, row_bytes, (rot & 2) != 0, sel.ids, sel.steps, cap, T, NKV, d_qb, true, nullptr, outb, tiles, e.st);
    n = differ(e.down(outa, nq), e.down(outb, nq));
    e.say(n == 0, "attention with BF16 gate rows (rot %d): %zu differ", rot, n);
    // K and V into the cells
    const size_t nk = (size_t) T * NKV * HD;
    std::vector<uint16_t> kb(nk), vb(nk);
    std::vector<float> kw(nk), vw(nk);
    const std::vector<float> g = e.gauss(2 * nk, 1.0f);
    for (size_t i = 0; i < nk; ++i) { kb[i] = bf16(g[i]); kw[i] = unbf(kb[i]); vb[i] = bf16(g[nk + i]); vw[i] = unbf(vb[i]); }
    float *d_kw = e.up(kw), *d_vw = e.up(vw);
    uint16_t *d_kb = e.up(kb), *d_vb = e.up(vb);
    const size_t cb = (size_t) (cells * row_bytes);
    uint8_t *k1 = e.dev<uint8_t>(cb), *v1 = e.dev<uint8_t>(cb), *k2 = e.dev<uint8_t>(cb), *v2 = e.dev<uint8_t>(cb);
    for (uint8_t* p : {k1, v1, k2, v2}) CK(cudaMemsetAsync(p, 0xA5, cb, e.st));
    const int skip = 5;
    int32_t* d_skip = e.up(std::vector<int32_t>{skip, 0, 0, 0});
    std::vector<int32_t> posk((size_t) T * NKV);
    for (int64_t t = 0; t < T; ++t)
        for (int h = 0; h < NKV; ++h) posk[(size_t) t * NKV + h] = (int32_t) (pos0 + t);
    K::QsaDecKvPost kp;
    kp.kcur = d_kw; kp.vcur = d_vw; kp.pos_k = e.up(posk); kp.k_norm = q_norm; kp.steps = sel.steps; kp.k_fq8 = k1; kp.v_fq8 = v1; kp.fq8_row_bytes = row_bytes; kp.fq8_skip = d_skip;
    kp.fq8_rot = rot; kp.max_cells = (int) cells; kp.eps = EPS; kp.part = 1;
    K::qsa_dec_kv_post(kp, (int) T, S, rs, e.st);
    fle_basalt_prows::kv_rows_bf16(d_kb, d_vb, q_norm, k2, v2, row_bytes, pos0, T, skip, NKV, rot, EPS, rs, e.st);
    n = differ(e.down(k1, cb), e.down(k2, cb)) + differ(e.down(v1, cb), e.down(v2, cb));
    e.say(n == 0, "k / v cells from BF16 rows (rot %d, %d rows skipped): %zu of %zu bytes differ", rot, skip, n, 2 * cb);
}

// The attention's levers against the kernel before them.  A row at position p selects 512 closed blocks (all of them where there are fewer) and its open block; `shared`:
// how much of a block's score all rows have in common (0: rows select on their own; the union of a tile is then as large as it gets).
void attention_levers(Env& e, int64_t pos0, int64_t T, float shared, bool fp64) {
    const int64_t cap = 2056, cells = pos0 + T, row_bytes = NKV * 272, W = NH * HD;
    const size_t nq = (size_t) (T * W);
    const auto cache = [&](std::vector<uint8_t>& v) {
        v.resize((size_t) (cells * row_bytes));
        std::uniform_real_distribution<float> sc(0.002f, 0.02f);
        for (size_t at = 0; at < v.size(); at += 34) {
            const uint16_t h = e.rng() % 500 == 0 ? (uint16_t) (e.rng() % 3 == 0 ? 0x7c00 : e.rng() % 64) : __half_as_ushort(__float2half_rn(sc(e.rng)));   // Inf reads as 0; subnormals
            std::memcpy(v.data() + at, &h, 2);
            for (int i = 0; i < 32; ++i) v[at + 2 + i] = (uint8_t) e.rng();
        }
        return e.up(v);
    };
    std::vector<uint8_t> hk, hv;
    uint8_t *kc = cache(hk), *vc = cache(hv);
    std::vector<int32_t> ids((size_t) (T * cap), 0), steps((size_t) T * K::kStepCount, 0);
    std::vector<float> pop((size_t) cells / 4 + 1);
    std::normal_distribution<float> g;
    for (float& x : pop) x = g(e.rng);
    std::vector<std::pair<float, int>> by;
    std::vector<int> mark((size_t) cells / 4 + 1, -1);
    int64_t blocks = 0;
    for (int64_t t = 0; t < T; ++t) {
        const int64_t p = pos0 + t, closed = p / 4;
        by.clear();
        for (int64_t b = 0; b < closed; ++b) by.push_back({closed <= 512 ? 0.0f : shared * pop[(size_t) b] + std::sqrt(1.0f - shared * shared) * g(e.rng), (int) b});
        const int64_t n = std::min<int64_t>(closed, 512);
        if (closed > n) std::nth_element(by.begin(), by.begin() + n, by.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::sort(by.begin(), by.begin() + n, [](const auto& a, const auto& b) { return a.second < b.second; });
        int32_t* row = ids.data() + t * cap;
        int w = 0;
        for (int64_t i = 0; i < n; ++i)
            for (int r = 0; r < 4; ++r) row[w++] = by[(size_t) i].second * 4 + r;
        for (int64_t c = closed * 4; c <= p; ++c) row[w++] = (int32_t) c;
        steps[(size_t) t * K::kStepCount + K::kStepWidth] = w;
        for (int i = 0; i < w; ++i) {
            int& m = mark[(size_t) (row[i] / 4)];
            blocks += m != (int) (t / 8);
            m = (int) (t / 8);
        }
    }
    int32_t *d_ids = e.up(ids), *d_steps = e.up(steps);
    const std::vector<float> qf = e.gauss(nq, 0.6f), gate = e.gauss(2 * nq, 1.0f);
    std::vector<uint16_t> q(nq);
    for (size_t i = 0; i < nq; ++i) q[i] = __half_as_ushort(__float2half_rn(qf[i]));
    uint16_t *d_q = e.up(q), *out = e.dev<uint16_t>(nq);
    float* d_gate = e.up(gate);
    void* scratch = e.dev<uint8_t>(fle_basalt_pattn::union_scratch_bytes(T));
    const size_t pb = PF::i8::plane_bytes(T, W);
    uint8_t *plane = e.dev<uint8_t>(pb), *plane2 = e.dev<uint8_t>(pb);
    const auto run = [&] {
        fle_basalt_pattn::union_attn(d_q, kc, vc, row_bytes, !fp64, d_ids, d_steps, cap, T, NKV, d_gate, false, nullptr, out, scratch, e.st, (int8_t*) plane, PF::i8::plane_scales(plane, T, W));
    };
    std::printf("      %lld rows from position %lld, shared %.2f: the union of a tile holds %.0f cells, a row uses %.0f\n", (long long) T, (long long) pos0, shared,
                4.0 * (double) blocks / (double) ((T + 7) / 8), (double) steps[(size_t) (T - 1) * K::kStepCount + K::kStepWidth]);
    struct Lever {
        const char* name;
        int pair, pack16, group, own, order, bundle, keys;
        int like;   // the lever whose bits it must repeat; -1: only rounding away from the first
    };
    const Lever levers[] = {
        {"the kernel before", 0, 0, 0, 0, 0, 0, 64, 0},     {"PAAR", 1, 0, 0, 0, 0, 0, 64, 0},
        {"PACK16", 0, 1, 0, 0, 0, 0, 64, 0},                {"GRUPPE", 0, 0, 1, 0, 0, 0, 64, 0},
        {"PAAR PACK16", 1, 1, 0, 0, 0, 0, 64, 0},           {"PAAR PACK16 GRUPPE", 1, 1, 1, 0, 0, 0, 64, 0},
        {"PAAR PACK16 EIGEN", 1, 1, 0, 1, 0, 0, 64, 0},     {"PAAR PACK16 GRUPPE EIGEN", 1, 1, 1, 1, 0, 0, 64, 0},
        {"ORDNUNG 2", 0, 0, 0, 0, 2, 0, 64, -1},            {"ORDNUNG 2 GRUPPE", 0, 0, 1, 0, 2, 0, 64, 8},
        {"without EIGEN", 1, 1, 1, 0, 2, 0, 64, 8},         {"the default", 1, 1, 1, 1, 2, 0, 64, 8},
        {"the default, STUFE 96", 1, 1, 1, 0, 2, 0, 96, -1}, {"the default, BUENDEL", 1, 1, 1, 1, 2, 1, 64, -1},
        {"the default, ORDNUNG 1", 1, 1, 1, 1, 1, 0, 64, -1},
    };
    std::vector<std::vector<uint16_t>> rows;
    double first = 0.0;
    for (const Lever& L : levers) {
        fle_basalt_pattn::union_attn_wahl(L.pair, L.pack16, L.group, L.own, L.order, L.bundle, L.keys);
        CK(cudaMemsetAsync(plane, 0, pb, e.st));
        CK(cudaMemsetAsync(plane2, 0, pb, e.st));
        run();
        rows.push_back(e.down(out, nq));
        const std::vector<uint16_t>& a = rows.back();
        PF::i8::quantize(out, PF::i8::In::F16, T, W, W, plane2, e.st);
        const size_t codes = differ(e.down(plane, pb), e.down(plane2, pb));
        size_t again = 0;   // other bits in five more runs: the blocks of a grid come in another order each time
        for (int i = 0; i < 5; ++i) {
            run();
            again = std::max(again, differ(a, e.down(out, nq)));
        }
        double d2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < nq; ++i) {
            const double x = __half2float(__ushort_as_half(a[i])), y = __half2float(__ushort_as_half(rows[0][i]));
            d2 += (x - y) * (x - y);
            r2 += y * y;
        }
        const double rms = std::sqrt(d2 / r2), ms = e.ms(run);
        if (rows.size() == 1) first = ms;
        const size_t off = L.like >= 0 ? differ(a, rows[(size_t) L.like]) : 0;
        e.say(codes == 0 && again == 0 && off == 0 && rms < 0.002, "%-26s %7.3f ms (%.2f)  %s %zu values off, relative RMS %.6f, int8 rows %zu bytes off, repeats %zu off", L.name, ms, ms / first,
              L.like == 0 ? "bits of the kernel before:" : L.like > 0 ? "bits of ORDNUNG 2:" : "rounding:", off, rms, codes, again);
    }
    if (!fp64) return;
    // the first and the last rows against softmax(k q / 16) v and the gate in FP64 (no V rotation here)
    const auto value = [&](const std::vector<uint8_t>& c, int cell, int h, int d) {
        const uint8_t* b = c.data() + (size_t) cell * row_bytes + h * 272 + (d / 32) * 34;
        uint16_t u;
        std::memcpy(&u, b, 2);
        return (u & 0x7c00) == 0x7c00 ? 0.0 : (double) __half2float(__ushort_as_half(u)) * (int8_t) b[2 + d % 32];
    };
    std::vector<double> err(rows.size(), 0.0);
    double all = 0.0;
    std::vector<double> kd((size_t) HD * 2100), vd((size_t) HD * 2100), pr(2100), y(HD);
    for (const int64_t t : {(int64_t) 0, (int64_t) 5, T - 2, T - 1}) {
        const int w = steps[(size_t) t * K::kStepCount + K::kStepWidth];
        for (int kv = 0; kv < NKV; ++kv) {
            for (int i = 0; i < w; ++i)
                for (int d = 0; d < HD; ++d) {
                    kd[(size_t) i * HD + d] = value(hk, ids[(size_t) (t * cap + i)], kv, d);
                    vd[(size_t) i * HD + d] = value(hv, ids[(size_t) (t * cap + i)], kv, d);
                }
            for (int h = kv * 8; h < kv * 8 + 8; ++h) {
                const size_t at = ((size_t) t * NH + h) * HD;
                double top = -1e300, sum = 0.0;
                for (int i = 0; i < w; ++i) {
                    double x = 0.0;
                    for (int d = 0; d < HD; ++d) x += kd[(size_t) i * HD + d] * __half2float(__ushort_as_half(q[at + d]));
                    top = std::max(top, pr[(size_t) i] = x / 16.0);
                }
                for (int i = 0; i < w; ++i) sum += pr[(size_t) i] = std::exp(pr[(size_t) i] - top);
                std::fill(y.begin(), y.end(), 0.0);
                for (int i = 0; i < w; ++i)
                    for (int d = 0; d < HD; ++d) y[(size_t) d] += pr[(size_t) i] / sum * vd[(size_t) i * HD + d];
                for (int d = 0; d < HD; ++d) {
                    const double want = y[(size_t) d] / (1.0 + std::exp(-(double) gate[((size_t) t * NH + h) * 2 * HD + HD + d]));
                    all += want * want;
                    for (size_t l = 0; l < rows.size(); ++l) {
                        const double x = __half2float(__ushort_as_half(rows[l][at + d])) - want;
                        err[l] += x * x;
                    }
                }
            }
        }
    }
    const double e0 = std::sqrt(err[0] / all), e1 = std::sqrt(err[11] / all), e2 = std::sqrt(err[12] / all), e3 = std::sqrt(err[13] / all);
    e.say(e0 < 0.004 && std::max({e1, e2, e3}) < 1.25 * e0 + 1e-4, "against FP64, relative RMS: the kernel before %.6f, the default %.6f, STUFE 96 %.6f, BUENDEL %.6f", e0, e1, e2, e3);
}

void draft_and_shared(Env& e) {
    const int64_t T = 77;
    // the draft's h rows, given in another order than they lie in memory
    float* rows = e.up(e.gauss((size_t) T * HC * N, 2.0f));
    float* gamma = e.up(e.gauss((size_t) HC * N, 0.1f, 1.0f));
    std::vector<const float*> ptr((size_t) T);
    for (int64_t t = 0; t < T; ++t) ptr[(size_t) t] = rows + (size_t) ((t * 5) % T) * HC * N;
    const float** d_ptr = e.up(ptr);
    const size_t n = (size_t) T * HC * N;
    uint16_t *a = e.dev<uint16_t>(n), *b = e.dev<uint16_t>(n);
    float* f = e.dev<float>(N);
    for (int st = 0; st < HC; ++st)
        for (int64_t t = 0; t < T; ++t) {
            K::native_qsa_rms_norm_weighted(ptr[(size_t) t] + (size_t) st * N, gamma + (size_t) st * N, f, N, 1, EPS, e.st);
            PF::to_f16(f, a + ((size_t) st * T + t) * N, N, e.st);
        }
    fle_basalt_prows::mtp_h_rows(d_ptr, gamma, b, T, EPS, e.st);
    size_t w = differ(e.down(a, n), e.down(b, n));
    e.say(w == 0, "the draft's h rows in one launch: %zu of %zu FP16 values differ", w, n);
    // the shared expert's SwiGLU as an int8 plane
    const int64_t W = 512;
    const std::vector<float> g = e.gauss((size_t) (2 * T * W), 1.5f);
    std::vector<uint16_t> ga((size_t) (T * W)), up((size_t) (T * W));
    for (size_t i = 0; i < ga.size(); ++i) { ga[i] = bf16(g[i]); up[i] = bf16(g[ga.size() + i]); }
    uint16_t *d_g = e.up(ga), *d_u = e.up(up), *h = e.dev<uint16_t>(ga.size());
    const size_t pb = PF::i8::plane_bytes(T, W);
    uint8_t *p1 = e.dev<uint8_t>(pb), *p2 = e.dev<uint8_t>(pb);
    CK(cudaMemsetAsync(p1, 0, pb, e.st));
    CK(cudaMemsetAsync(p2, 0, pb, e.st));
    PF::swiglu_pair_f16(d_g, d_u, h, T, W, e.st);
    PF::i8::quantize(h, PF::i8::In::F16, T, W, W, p1, e.st);
    PF::swiglu_pair_i8(d_g, d_u, p2, T, e.st, W);
    w = differ(e.down(p1, pb), e.down(p2, pb));
    e.say(w == 0, "SwiGLU into the int8 plane: %zu of %zu bytes differ", w, pb);
}

}  // namespace

// 0: every check passed; else the number of failed checks, or -1 on an error (printed)
extern "C" __attribute__((visibility("default"))) int fle_basalt_prompt_selftest(int gpu, int rows) {
    try {
        namespace q4 = basalt::models::qwen4exp;
        q4::active_shape_index_ref() = q4::kA3bShape;
        CK(cudaSetDevice(gpu));
        const K::QsaShapes S = shapes();
        int bad = 0;
        const auto run = [&](auto f) {   // the buffers of one check go before the next one
            Env e;
            CK(cudaStreamCreateWithFlags(&e.st, cudaStreamNonBlocking));
            f(e);
            CK(cudaStreamSynchronize(e.st));
            bad += e.bad;
        };
        for (const int64_t p : {(int64_t) 0, (int64_t) 1900, (int64_t) 9001, (int64_t) 17000, (int64_t) 130000, (int64_t) 300003})
            run([&](Env& e) { selection(e, S, p, 100, false); });
        const int64_t T = rows > 0 ? rows : 300;
        // the attention's levers: on random rows, by position and by how much the rows' selections have in common
        run([&](Env& e) { attention_levers(e, 700, T, 0.0f, false); });
        run([&](Env& e) { attention_levers(e, 9000, std::min<int64_t>(T, 300), 0.8f, true); });
        for (const float shared : {0.0f, 0.8f, 0.95f}) run([&](Env& e) { attention_levers(e, 9000, T, shared, false); });
        run([&](Env& e) { attention_levers(e, 17003, T, 0.8f, false); });
        run([&](Env& e) { attention_levers(e, 28001, T, 0.8f, false); });
        // the checks below compare bits with the kernel that sums a union by position
        fle_basalt_pattn::union_attn_wahl(1, 1, 1, 1, 0, 0, 64);
        run([&](Env& e) { rows_and_attention(e, S, 9001, T, 3); });
        run([&](Env& e) { rows_and_attention(e, S, 100, T, 0); });
        run([&](Env& e) { rows_and_attention(e, S, 30000, T, 3); });
        run([&](Env& e) { draft_and_shared(e); });
        return bad;
    } catch (const std::exception& x) {
        std::printf("FAIL  exception: %s\n", x.what());
        return -1;
    }
}
