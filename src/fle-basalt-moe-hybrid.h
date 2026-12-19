#pragma once
// Marble V5c, Basalt side (FLE_BASALT_MOE_HYBRID=1, 14.12.2026), LOSSY: with FLE_BASALT_MOE_CACHE=1 a miss of a cached layer that is used by at most
// FLE_BASALT_MOE_HYBRID_ROWS rows of the window (default 0 = any) is not staged over the bus; this pool computes it on the CPU from FLE's host experts
// (ggml's CPU kernels: the activation goes to the vec_dot type, Q8_K for IQ4_XS / Q4_K / Q5_K, where CUDA uses q8_1, so not bit-equal to a hit;
// KLD gate +0.0017 per text).  The device writes one job per layer into the box (fle_basalt.h) and waits for its rows before the combine,
// so the combine's sum keeps its order (Basalt upstream: expert_dispatch.cpp, kind -1 CPU).
// One job at a time.  Thread 0 polls seq_post, copies the job, publishes it to the other threads; four spin barriers per job
// (activation, gate/up/SwiGLU, h to the down's vec_dot type, down); thread 0 writes seq_done after all rows are written.
// Header-only so the CPU check (scripts/fle/marble-v5c/basalt_hybrid_pruef.cpp) runs the same code without a GPU.
#include "fle_basalt.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>

// Packages built with GGML_BACKEND_DL load the CPU backend at run time, so libllama cannot link its type traits: there the
// pool is never started (fle-basalt-shadow.cpp refuses FLE_BASALT_MOE_HYBRID) and this returns nothing.
static inline const struct ggml_type_traits_cpu * fle_mh_traits(enum ggml_type t) {
#if defined(GGML_BACKEND_DL)
    (void) t;
    return nullptr;
#else
    return ggml_get_type_traits_cpu(t);
#endif
}
#endif

namespace fle_mh {

inline void pause() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

inline int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct layer {
    const uint8_t * d[3] = {};   // host experts gate / up / down, expert e at d + e * nb2, row r at + r * nb1
    size_t nb1[3] = {}, nb2[3] = {};
    ggml_type t[3] = {GGML_TYPE_COUNT, GGML_TYPE_COUNT, GGML_TYPE_COUNT};
};

struct pool {
    fle_basalt_moehybrid_box * box = nullptr;
    std::vector<layer> L;        // by layer index (unused layers: d == nullptr)
    int n_embd = 0, n_ff = 0, n_thr = 6;
    int64_t spin_us = 3000;      // keep polling this long after a window (back-to-back decode windows keep the threads hot)
    std::vector<int> cores;
    const int32_t * b_ent = nullptr;
    const int32_t * b_eid = nullptr;
    const float * b_x = nullptr;
    float * b_out = nullptr;
    // the job being computed (thread 0 writes it before publishing `job`)
    int j_il = 0, j_tok = 0, j_n = 0;
    int32_t j_ent[FLE_BASALT_MOEHYBRID_MAX_ENT] = {}, j_eid[FLE_BASALT_MOEHYBRID_MAX_ENT] = {};
    bool j_bad = false;
    std::atomic<uint32_t> job{0};
    std::atomic<int> c0{0}, c1{0}, c2{0}, c3{0};
    std::atomic<int> active{0};
    std::atomic<int64_t> last_active_us{0};
    std::mutex m;
    std::condition_variable cv;
    std::vector<uint8_t> xq[2];  // the tokens' activation in gate's / up's vec_dot type [max_tok][n_embd * 4 bytes at most]
    std::vector<float> h;        // [max_ent][n_ff]
    std::vector<uint8_t> hq;     // [max_ent][n_ff * 4 bytes at most]
    std::atomic<uint64_t> n_jobs{0}, n_ent{0}, n_bad{0}, us_jobs{0};
};

inline void quant(ggml_type t, const float * x, void * y, int64_t n) {
    const ggml_type vt = fle_mh_traits(t)->vec_dot_type;
    if (vt == GGML_TYPE_F32) {
        std::memcpy(y, x, (size_t) n * sizeof(float));
        return;
    }
    fle_mh_traits(vt)->from_float(x, y, n);
}

inline void barrier(std::atomic<int> & c, int n) {
    c.fetch_add(1, std::memory_order_acq_rel);
    while (c.load(std::memory_order_acquire) < n) {
        pause();
    }
}

// one thread's share of a job
inline void run(pool & P, int tid) {
    const int T = P.j_tok, n = P.j_bad ? 0 : P.j_n, nt = P.n_thr;
    const layer & Ly = P.L[P.j_bad ? 0 : P.j_il];
    const int64_t E = P.n_embd, F = P.n_ff;
    const auto * tg = n > 0 ? fle_mh_traits(Ly.t[0]) : nullptr;
    const auto * tu = n > 0 ? fle_mh_traits(Ly.t[1]) : nullptr;
    const auto * td = n > 0 ? fle_mh_traits(Ly.t[2]) : nullptr;
    const size_t sg = n > 0 ? ggml_row_size(tg->vec_dot_type, E) : 0, su = n > 0 ? ggml_row_size(tu->vec_dot_type, E) : 0;
    const size_t sd = n > 0 ? ggml_row_size(td->vec_dot_type, F) : 0;
    // 0: the activation of the window's tokens in gate's and up's vec_dot types
    if (n > 0) {
        for (int t = tid; t < T; t += nt) {
            quant(Ly.t[0], P.b_x + (size_t) t * E, P.xq[0].data() + (size_t) t * sg, E);
            quant(Ly.t[1], P.b_x + (size_t) t * E, P.xq[1].data() + (size_t) t * su, E);
        }
    }
    barrier(P.c0, nt);
    // 1: gate and up rows, SwiGLU (silu(gate) * up, as LLM_FFN_SILU + LLM_FFN_PAR)
    const int64_t tot1 = (int64_t) n * F;
    for (int64_t i = tot1 * tid / nt; i < tot1 * (tid + 1) / nt; ++i) {
        const int q = (int) (i / F), r = (int) (i % F);
        const size_t e = (size_t) P.j_eid[q];
        const int t = P.j_ent[q] / 8;
        float g = 0.0f, u = 0.0f;
        tg->vec_dot((int) E, &g, 0, Ly.d[0] + e * Ly.nb2[0] + (size_t) r * Ly.nb1[0], 0, P.xq[0].data() + (size_t) t * sg, 0, 1);
        tu->vec_dot((int) E, &u, 0, Ly.d[1] + e * Ly.nb2[1] + (size_t) r * Ly.nb1[1], 0, P.xq[1].data() + (size_t) t * su, 0, 1);
        P.h[(size_t) q * F + r] = g / (1.0f + std::exp(-g)) * u;
    }
    barrier(P.c1, nt);
    // 2: h in the down's vec_dot type
    for (int q = tid; q < n; q += nt) {
        quant(Ly.t[2], P.h.data() + (size_t) q * F, P.hq.data() + (size_t) q * sd, F);
    }
    barrier(P.c2, nt);
    // 3: down rows into the box
    const int64_t tot3 = (int64_t) n * E;
    for (int64_t i = tot3 * tid / nt; i < tot3 * (tid + 1) / nt; ++i) {
        const int q = (int) (i / E), r = (int) (i % E);
        const size_t e = (size_t) P.j_eid[q];
        float v = 0.0f;
        td->vec_dot((int) F, &v, 0, Ly.d[2] + e * Ly.nb2[2] + (size_t) r * Ly.nb1[2], 0, P.hq.data() + (size_t) q * sd, 0, 1);
        P.b_out[(size_t) q * E + r] = v;
    }
    P.c3.fetch_add(1, std::memory_order_acq_rel);
}

inline void thread_main(pool * P, int tid) {
#if defined(__linux__)
    if (!P->cores.empty()) {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(P->cores[(size_t) tid % P->cores.size()], &s);
        pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
    }
#endif
    uint32_t seen = 0;
    int idle = 0;
    for (;;) {
        if (!P->active.load(std::memory_order_acquire) && ++idle >= 4096) {
            idle = 0;
            if (now_us() - P->last_active_us.load(std::memory_order_relaxed) > P->spin_us) {
                std::unique_lock<std::mutex> lk(P->m);
                P->cv.wait(lk, [&] { return P->active.load() != 0; });
            }
        }
        uint32_t p;
        int64_t t0 = 0;
        if (tid == 0) {
            p = P->box->seq_post;
            if (p == seen) {
                pause();
                continue;
            }
            std::atomic_thread_fence(std::memory_order_acquire);
            t0 = now_us();
            const uint32_t n = P->box->n_ent, il = P->box->il, T = P->box->n_tok;
            P->j_bad = n > P->box->max_ent || T > P->box->max_tok || il >= P->L.size() || P->L[il].d[0] == nullptr;
            P->j_n = P->j_bad ? 0 : (int) n;
            P->j_il = (int) il;
            P->j_tok = P->j_bad ? 0 : (int) T;
            for (int q = 0; q < P->j_n; ++q) {
                P->j_ent[q] = P->b_ent[q];
                P->j_eid[q] = P->b_eid[q];
                if (P->j_eid[q] < 0 || P->j_eid[q] >= 256 || P->j_ent[q] < 0 || P->j_ent[q] / 8 >= P->j_tok) {
                    P->j_bad = true;
                }
            }
            P->c0.store(0, std::memory_order_relaxed);
            P->c1.store(0, std::memory_order_relaxed);
            P->c2.store(0, std::memory_order_relaxed);
            P->c3.store(0, std::memory_order_relaxed);
            P->job.store(p, std::memory_order_release);
        } else {
            p = P->job.load(std::memory_order_acquire);
            if (p == seen) {
                pause();
                continue;
            }
        }
        seen = p;
        idle = 0;
        run(*P, tid);
        if (tid == 0) {
            while (P->c3.load(std::memory_order_acquire) < P->n_thr) {
                pause();
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            P->box->seq_done = p;   // a bad job gets its (zero) answer too: the device must not wait for the timeout; the rows are wrong, the counter says so
            P->n_jobs.fetch_add(1, std::memory_order_relaxed);
            P->n_ent.fetch_add((uint64_t) P->j_n, std::memory_order_relaxed);
            if (P->j_bad) {
                P->n_bad.fetch_add(1, std::memory_order_relaxed);
            }
            P->us_jobs.fetch_add((uint64_t) (now_us() - t0), std::memory_order_relaxed);
        }
    }
}

// "16-23" or "16,17,20-23"
inline std::vector<int> parse_cores(const char * s) {
    std::vector<int> v;
    if (s == nullptr) {
        return v;
    }
    std::string str(s);
    size_t pos = 0;
    while (pos < str.size()) {
        size_t end = str.find(',', pos);
        if (end == std::string::npos) {
            end = str.size();
        }
        const std::string item = str.substr(pos, end - pos);
        const size_t dash = item.find('-');
        const int lo = std::atoi(item.c_str());
        const int hi = dash == std::string::npos ? lo : std::atoi(item.c_str() + dash + 1);
        for (int c = lo; c <= hi && c >= 0 && c < 1024; ++c) {
            v.push_back(c);
        }
        pos = end + 1;
    }
    return v;
}

// The pool's cores within the process's CPU affinity (taskset, CPUAffinity=, a booking): pthread_setaffinity_np would otherwise move the
// threads onto cores the process was not given (14.12.2026: FLE_MOE_HYBRID_CORES=18-23 while fle_ab ran under taskset -c 24-31).
// Cores of `want` outside the affinity are dropped; if none is left, the pool takes the last n_thr cores of the affinity. Empty `want`:
// empty (the threads inherit the affinity). `txt` gets the cores used and what was dropped, for the start line.
inline std::vector<int> fit_cores(const std::vector<int> & want, int n_thr, std::string & txt) {
    txt.clear();
    if (want.empty()) {
        return want;
    }
    std::vector<int> allowed;
#if defined(__linux__)
    cpu_set_t s;
    CPU_ZERO(&s);
    if (sched_getaffinity(0, sizeof(s), &s) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &s)) {
                allowed.push_back(c);
            }
        }
    }
#endif
    auto list = [](const std::vector<int> & v) {
        std::string r;
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) {
                r += ',';
            }
            r += std::to_string(v[i]);
        }
        return r;
    };
    if (allowed.empty()) {   // affinity unknown: as asked
        txt = list(want);
        return want;
    }
    std::vector<int> keep, drop;
    for (int c : want) {
        bool in = false;
        for (int a : allowed) {
            in = in || a == c;
        }
        (in ? keep : drop).push_back(c);
    }
    if (keep.empty()) {
        const size_t n = std::min(allowed.size(), (size_t) std::max(1, n_thr));
        keep.assign(allowed.end() - (std::ptrdiff_t) n, allowed.end());
        txt = list(keep) + " (FLE_MOE_HYBRID_CORES " + list(want) + " outside the process affinity " + list(allowed) + ": last " + std::to_string(n) + " of the affinity)";
    } else if (!drop.empty()) {
        txt = list(keep) + " (dropped outside the process affinity: " + list(drop) + ")";
    } else {
        txt = list(keep);
    }
    return keep;
}

// bytes of the box for these sizes
inline size_t box_bytes(int n_embd, uint32_t max_tok, uint32_t max_ent) {
    return FLE_BASALT_MOEHYBRID_HDR + 8ull * max_ent + 4ull * (size_t) n_embd * (max_tok + max_ent);
}

// fills the box's header and the pool's views; the caller fills P.L, then calls start()
inline void init(pool & P, fle_basalt_moehybrid_box * box, int n_embd, int n_ff, uint32_t max_tok, uint32_t max_ent, uint32_t max_rows, uint32_t timeout_us) {
    std::memset((void *) box, 0, box_bytes(n_embd, max_tok, max_ent));
    box->magic = FLE_BASALT_MOEHYBRID_MAGIC;
    box->n_embd = (uint32_t) n_embd;
    box->max_tok = max_tok;
    box->max_ent = max_ent;
    box->max_rows = max_rows;
    box->timeout_us = timeout_us;
    P.box = box;
    P.n_embd = n_embd;
    P.n_ff = n_ff;
    P.b_ent = (const int32_t *) ((const uint8_t *) box + FLE_BASALT_MOEHYBRID_HDR);
    P.b_eid = P.b_ent + max_ent;
    P.b_x = (const float *) (P.b_eid + max_ent);
    P.b_out = (float *) ((uint8_t *) box + FLE_BASALT_MOEHYBRID_HDR + 8ull * max_ent) + (size_t) n_embd * max_tok;
    P.xq[0].assign((size_t) max_tok * n_embd * 4, 0);
    P.xq[1].assign((size_t) max_tok * n_embd * 4, 0);
    P.h.assign((size_t) max_ent * n_ff, 0.0f);
    P.hq.assign((size_t) max_ent * n_ff * 4, 0);
}

inline void start(pool * P) {
    for (int t = 0; t < P->n_thr; ++t) {
        std::thread(thread_main, P, t).detach();   // the pool lives as long as the process
    }
}

inline void window_begin(pool * P) {
    {
        std::lock_guard<std::mutex> lk(P->m);
        P->active.store(1, std::memory_order_release);
    }
    P->cv.notify_all();
}

inline void window_end(pool * P) {
    P->last_active_us.store(now_us(), std::memory_order_relaxed);
    P->active.store(0, std::memory_order_release);
}

}  // namespace fle_mh
