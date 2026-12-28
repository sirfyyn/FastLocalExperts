// fle_vhead.h - FLE code (MIT like the rest of FLE): Basalt's two-stage Q8_0 output head (q80_vhead.cu) for the candidate lists of the decode windows.
//
// FLE_BASALT_VHEAD=1 (default 0; needs FLE_BASALT_KAND=1 and a Q8_0 output.weight).  A window that asks for candidate lists (n_cand > 0) screens every row of the head on the top bits of
// its codes and scores only the rows exactly that can be among the n_cand largest; the lists are the ones of the whole head, bit for bit (the exact rows are summed in native_mmvq's
// order).  Every other entry of the row is an upper bound: a caller that needs whole rows asks for them (fle_basalt_window_rows, which runs the plain head on the kept q8_1 rows).
// Windows without lists (n_cand = 0: pending rows, T = 1 steps, prompt) get every row exactly.
//
// FLE_BASALT_VHEAD_BITS picks the screen:
//   4 (default)  18 of 34 bytes a block from a copy that holds nothing else: n_vocab x 1152 bytes (Tess: 272.8 MiB, and 15.2 MiB of lists).  The margin is statistical,
//                FLE_BASALT_VHEAD_SIGMA standard deviations of what the dropped bits can add (8; see q80_vhead.hpp for the bound: 1e-21 a column), and every exactly scored row is
//                checked against it: a row outside its margin rebuilds the window's lists from the plain head, and more than one such window in 1000 turns the screen off.
//   3            14 bytes a block (212.2 MiB), twice the spread, sigma 7 by default: fewer bytes for the screen, more exact rows.  A trial.
//   6 (or 0)     Basalt's form: 26 of 34 bytes a block from bit planes of the whole head (515.3 MiB) with a proven margin.
// FLE_BASALT_KAND_LISTE (default 1; 4 and 3 bits only): the candidate kernel reads the exact rows' own list; 0 scans the whole rows as before (without the margin check).
//
// The copy is made at the first window with lists, i.e. after the prompt chain, and only when FLE_BASALT_VHEAD_FREI MiB (default 400) stay free behind it; without the room the plain
// head stays.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"

namespace fle_basalt {

struct VHead {
    static constexpr int kIn = 2048, kCols = 8, kType = 8;   // GGML_TYPE_Q8_0
    uint8_t* planes = nullptr;   ///< device: what the screen reads (the whole rows as bit planes, or the coarse copy); nullptr: the plain head
    const uint8_t* q8_0 = nullptr;   ///< output.weight's own rows (device, the weights'): the coarse form's exact rows
    uint8_t* xq = nullptr;       ///< device: the q8_1 rows of the last window's head input (kept for whole rows on demand)
    uint8_t* scratch = nullptr;
    basalt::kernels::Q80pLists* lists = nullptr;   ///< device: the exact rows' lists (coarse form)
    int* keep_dev = nullptr;     ///< device word: the list length of the running chain (0 = every row exact); read by the captured graphs
    int keep = 0;                ///< what keep_dev holds
    int32_t up = 0;              ///< host staging of it
    bool tried = false;
    bool aus = false;            ///< rows left their margins too often: every row exactly from then on
    int rows = 0, out0 = 0;      ///< the last window with lists: its rows and first output row (rows = 0: head_logits holds whole rows)
    float weit = 0.0f;           ///< the largest |exact - screened| seen so far, in margins
    uint64_t n_win = 0, n_whole = 0, n_neu = 0;   ///< windows with lists, calls for whole rows, lists built again from the plain head

    ~VHead() {
        for (void* p : {(void*) planes, (void*) xq, (void*) scratch, (void*) lists, (void*) keep_dev}) if (p) cudaFree(p);
    }

    static bool wanted() {
        static const bool on = std::getenv("FLE_BASALT_VHEAD") != nullptr && std::strcmp(std::getenv("FLE_BASALT_VHEAD"), "1") == 0;
        return on;
    }
    /// The screen's bits a code: 4 (default), 3, or 6 for Basalt's form
    static int bits() {
        static const int b = [] {
            const char* v = std::getenv("FLE_BASALT_VHEAD_BITS");
            const int n = v != nullptr && *v != 0 ? std::atoi(v) : 4;
            return n == 4 || n == 3 ? n : 6;
        }();
        return b;
    }
    /// The coarse form's margin in standard deviations (4 .. 45; at 45 it is as wide as the worst case)
    static float sigma() {
        static const float s = [] {
            const char* v = std::getenv("FLE_BASALT_VHEAD_SIGMA");
            const float f = v != nullptr && *v != 0 ? (float) std::atof(v) : 0.0f;
            return f > 0.0f ? std::min(std::max(f, 4.0f), 45.0f) : bits() == 3 ? 7.0f : 8.0f;
        }();
        return s;
    }
    static bool kand_liste() {
        static const bool on = std::getenv("FLE_BASALT_KAND_LISTE") == nullptr || std::strcmp(std::getenv("FLE_BASALT_KAND_LISTE"), "0") != 0;
        return on;
    }
    /// The copy from the Q8_0 rows `w` (device).  True when the two-stage head is on afterwards for the first time (the captured graphs hold the plain head: drop them).
    bool make(int type, const void* w, int n_vocab, cudaStream_t cs) {
        if (tried || !wanted()) return false;
        tried = true;
        if (type != kType || w == nullptr) {
            std::fprintf(stderr, "fle-basalt: FLE_BASALT_VHEAD=1: output.weight is not Q8_0 on the card: the plain head stays\n");
            return false;
        }
        const bool grob = bits() != 6;
        const size_t bytes = grob ? basalt::kernels::q80c_bytes(kIn, n_vocab, bits()) : (size_t) n_vocab * (kIn / 32) * 34;
        const size_t l_bytes = grob ? basalt::kernels::q80c_list_bytes(n_vocab) : 0;
        const size_t frei = (size_t) (std::getenv("FLE_BASALT_VHEAD_FREI") != nullptr ? std::max(0, std::atoi(std::getenv("FLE_BASALT_VHEAD_FREI"))) : 400) << 20;
        size_t f = 0, t = 0;
        cudaMemGetInfo(&f, &t);
        const auto al = [](void** p, size_t n) { return cudaMalloc(p, n + 256) == cudaSuccess && cudaMemset(*p, 0, n) == cudaSuccess; };
        const bool room = f >= bytes + l_bytes + frei;
        if (!room || !al((void**) &planes, bytes) || !al((void**) &xq, basalt::kernels::native_q8_1_bytes(kIn, kCols)) || !al((void**) &scratch, basalt::kernels::q80p_vhead_scratch_bytes()) ||
            (grob && !al((void**) &lists, l_bytes)) ||
            !al((void**) &keep_dev, 16) || cudaDeviceSynchronize() != cudaSuccess ||   // the memsets run on the default stream, which `cs` does not wait for: without this they zeroed rows of the copy
            (!grob && cudaMemcpyAsync(planes, w, bytes, cudaMemcpyDeviceToDevice, cs) != cudaSuccess)) {
            std::fprintf(stderr, "fle-basalt: FLE_BASALT_VHEAD=1: no room for the screen's copy of the head (%.1f MiB and %.0f MiB to stay free, %.0f MiB free now): the plain head stays\n",
                         (bytes + l_bytes) / 1048576.0, frei / 1048576.0, f / 1048576.0);
            cudaGetLastError();
            for (uint8_t** p : {&planes, &xq, &scratch}) { if (*p) cudaFree(*p); *p = nullptr; }
            if (lists) { cudaFree(lists); lists = nullptr; }
            if (keep_dev) { cudaFree(keep_dev); keep_dev = nullptr; }
            return false;
        }
        q8_0 = (const uint8_t*) w;
        if (grob) basalt::kernels::q80c_pack(w, planes, kIn, n_vocab, bits(), cs);
        else basalt::kernels::q80p_pack(planes, kIn, n_vocab, cs);
        cudaStreamSynchronize(cs);
        if (grob)
            std::fprintf(stderr, "fle-basalt: two-stage output head on (FLE_BASALT_VHEAD=1): screen on %d bits, margin %.1f sigma, %s; %.1f MiB, %.0f MiB free\n", bits(), sigma(),
                         kand_liste() ? "candidates from the exact rows' list" : "candidates by scan", (bytes + l_bytes) / 1048576.0, (f - bytes - l_bytes) / 1048576.0);
        else
            std::fprintf(stderr, "fle-basalt: two-stage output head on (FLE_BASALT_VHEAD=1): %.1f MiB of bit planes, %.0f MiB free\n", bytes / 1048576.0, (f - bytes) / 1048576.0);
        return true;
    }
    /// Before a chain: the list length its head runs with
    cudaError_t set_keep(int k, cudaStream_t cs) {
        rows = 0;
        if (aus) k = 0;
        if (planes == nullptr || k == keep) return cudaSuccess;
        keep = k;
        up = k;
        return cudaMemcpyAsync(keep_dev, &up, 4, cudaMemcpyHostToDevice, cs);   // (`up` is written again only by the next chain's call, after a wait for this one)
    }
    /// The head of T rows (mixed [T][2048], FP32) into y [T][n_vocab]
    void run(const float* mixed, float* y, int n_vocab, int T, cudaStream_t cs, bool pdl) {
        basalt::kernels::PdlScope ps(pdl, true);   // the quantizer plain (it follows the hc read), the screen and the exact rows its programmatic dependents: both wait (pdl_wait)
                                                   // before they read what the kernel before them writes; only weights and the list length are read earlier
        basalt::kernels::native_quantize_q8_1(mixed, xq, kIn, T, cs);
        if (lists != nullptr) basalt::kernels::q80c_vhead(q8_0, planes, bits(), sigma(), xq, y, kIn, n_vocab, T, keep_dev, scratch, lists, cs);
        else basalt::kernels::q80p_vhead(planes, xq, y, kIn, n_vocab, T, keep_dev, scratch, cs);
    }
    /// The columns' thresholds of the running lists (device [8]; every entry below its column's is no candidate), nullptr without them
    const float* thresholds() const { return planes != nullptr && keep > 0 ? basalt::kernels::q80p_vhead_thresholds(scratch) : nullptr; }
    /// The exact rows' lists of the running chain for the candidate kernel (device), nullptr: it scans the rows
    const basalt::kernels::Q80pLists* kand() const { return lists != nullptr && keep > 0 && kand_liste() ? lists : nullptr; }
    /// After the wait for a window with kand(): its largest deviation (the word the candidate kernel copied).  True: a row left its margin, so the lists are not certain; the caller
    /// builds them from the plain head.  When that is not a rarity (more than 3 windows and one in 1000) the windows after this one score every row.
    bool ausserhalb(int32_t wort) {
        if (kand() == nullptr) return false;
        float d = 0.0f;
        std::memcpy(&d, &wort, 4);
        weit = std::max(weit, d);
        if (!(d > 1.0f)) return false;
        if (++n_neu <= 3) std::fprintf(stderr, "fle-basalt: two-stage output head: a row lies %.2f margins from its screened value: this window's lists come from the plain head\n", d);
        if (n_neu > 3 + n_win / 1000 && !aus) {
            aus = true;
            std::fprintf(stderr, "fle-basalt: two-stage output head: that happened in %llu of %llu windows: the screen is off from now on\n", (unsigned long long) n_neu, (unsigned long long) n_win + 1);
        }
        return true;
    }
};

// The draft layer's shortlist head on the same kind of screen (FLE_BASALT_MTP_KOPF=4 or 3 bits a code, default 0: every row of the list exactly, as before; FLE_BASALT_MTP_KOPF_SIGMA:
// the margin in standard deviations, default 5).  A draft step reads 18 (or 14) of 34 bytes a block and scores exactly the rows that can win the draw or hold the largest logit, so the
// drafted token is the whole list's (but for a row outside its margin, below 1e-10 a pair of rows by the model of the noise); the stop rule's sums see screened values for the rest and
// move in the third decimal.  Needs FLE_WURF, FLE_BASALT_MTP_WURF_B and a Q8_0 list; the first step takes it only when FLE does not read its logits row (FLE_BASALT_KETTE_TOK0=1).
struct EntwurfKopf {
    static constexpr int kIn = 2048;
    uint8_t* grob = nullptr;    ///< device: the screen's copy of the list, room for every context row
    void* scratch = nullptr;
    int n_max = 0;

    static int bits() {
        static const int b = [] {
            const char* v = std::getenv("FLE_BASALT_MTP_KOPF");
            const int n = v != nullptr ? std::atoi(v) : 0;
            return n == 3 ? 3 : n > 0 ? 4 : 0;
        }();
        return b;
    }
    static float sigma() {
        static const float s = [] {
            const char* v = std::getenv("FLE_BASALT_MTP_KOPF_SIGMA");
            const float f = v != nullptr ? (float) std::atof(v) : 0.0f;
            return f > 0.0f ? std::min(std::max(f, 2.0f), 45.0f) : 5.0f;
        }();
        return s;
    }
    void weg() {
        if (grob) cudaFree(grob);
        if (scratch) cudaFree(scratch);
        grob = nullptr; scratch = nullptr; n_max = 0;
    }
    ~EntwurfKopf() { weg(); }
    /// The copy of rows [0, n) of the list `w` (Q8_0, device) with room for n_max rows.  Without memory for it the plain head stays.
    void make(const void* w, int n, int n_rows_max, cudaStream_t cs) {
        weg();
        if (bits() == 0 || w == nullptr || n <= 0) return;
        const size_t bytes = basalt::kernels::q80c_bytes(kIn, n_rows_max, bits()), sb = basalt::kernels::q80w_scratch_bytes(n_rows_max);
        if (cudaMalloc((void**) &grob, bytes + 256) != cudaSuccess || cudaMalloc(&scratch, sb) != cudaSuccess || cudaMemset(grob, 0, bytes + 256) != cudaSuccess ||
            cudaMemset(scratch, 0, sb) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {   // the memsets run on the default stream, which `cs` does not wait for
            cudaGetLastError();
            weg();
            std::fprintf(stderr, "fle-basalt mtp: FLE_BASALT_MTP_KOPF: no room for the screen's copy of the shortlist (%.1f MiB): the plain head stays\n", bytes / 1048576.0);
            return;
        }
        n_max = n_rows_max;
        basalt::kernels::q80c_pack(w, grob, kIn, n, bits(), cs);
        cudaStreamSynchronize(cs);
        std::fprintf(stderr, "fle-basalt mtp: two-stage shortlist head (FLE_BASALT_MTP_KOPF): screen on %d bits, margin %.1f sigma, %.1f MiB\n", bits(), sigma(), (bytes + sb) / 1048576.0);
    }
    /// Rows [von, bis) of `w` were written on `cs`: their copy
    void zeilen(const void* w, int von, int bis, cudaStream_t cs) {
        if (grob == nullptr || bis <= von) return;
        basalt::kernels::q80c_pack((const uint8_t*) w + (size_t) von * (kIn / 32 * 34), grob + basalt::kernels::q80c_bytes(kIn, von, bits()), kIn, bis - von, bits(), cs);
    }
    /// The head of one row on its q8_1 values xq: y [n] holds what the draw with (inv_td, key, noise) needs
    void run(const void* w, const void* xq, float* y, const int32_t* ids, int n, float inv_td, uint64_t key, bool noise, cudaStream_t cs) const {
        basalt::kernels::q80w_head(w, grob, bits(), sigma(), xq, y, ids, kIn, n, inv_td, (unsigned long long) key, noise, scratch, cs);
    }
    /// The counters so far (waits for the device)
    basalt::kernels::Q80wStand stand() const {
        basalt::kernels::Q80wStand s{};
        if (scratch != nullptr && cudaMemcpy(&s, scratch, sizeof(s), cudaMemcpyDeviceToHost) != cudaSuccess) cudaGetLastError();
        return s;
    }
};

}  // namespace fle_basalt
