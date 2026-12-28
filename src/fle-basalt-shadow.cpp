// fle-basalt-shadow.cpp - FLE code (MIT like the rest of FLE), Basalt port M2d step S2a: the shadow mode FLE_BASALT=schatten,
// and step S2b: the replace mode FLE_BASALT=1 (see the block "S2b replace mode" below).
//
// FLE computes every token exactly as before.  For each decode ubatch with one token (n_tokens == 1, one sequence) this file
//   * before FLE's memory is applied (fle_basalt_shadow_pre): hands FLE's cell state of the sequence over to libfle-basalt.so's arena
//     (GDN state + conv + PLE history of layer 1, K/V and indexer of the QSA layers) - Basalt's snapshot before the step;
//   * after FLE's graph has run (fle_basalt_shadow_post): lets Basalt compute the same step from FLE's embedding row and PLE row and compares
//     Basalt's logits with FLE's: top-1 equal?, KL(FLE || Basalt), top-10 overlap, FLE's top-1/top-2 gap, one line per step in
//     FLE_BASALT_SCHATTEN_LOG, a summary at the end.
// Basalt's results are only compared, never used.  Everything is behind FLE_BASALT_DECODE and FLE_BASALT=schatten; not set = one static bool test.
//
// llama_context / llama_memory internals are read through `#define private public` in this translation unit only (no change to FLE's headers).
#ifdef FLE_BASALT_DECODE

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define private public
#define protected public
#include "llama-context.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#undef private
#undef protected

#include "fle-basalt.h"
#include "fle-basalt-moe-hybrid.h"   // Marble V5c, Basalt side: the CPU pool
#include "../include/fle_wurf.h"        // fle_frueh_req
#if defined(__linux__)
#include <dlfcn.h>
#endif

#include "ggml-backend.h"
#include "ggml.h"

namespace {

constexpr int kNLayer = 40, kEmbd = 2048, kVocab = 248320, kTopN = 10;

bool env_is(const char * name, const char * value) {
    const char * v = std::getenv(name);
    return v != nullptr && std::strcmp(v, value) == 0;
}

// 0 = off, 1 = shadow (S2a), 2 = replace (S2b), 3 = only the state dump (FLE_BASALT_DUMP_STATE, no Basalt)
int compute_mode() {
    const char * v = std::getenv("FLE_BASALT");
    if (v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0) {
        return std::strcmp(v, "schatten") == 0 ? 1 : 2;
    }
    return std::getenv("FLE_BASALT_DUMP_STATE") != nullptr ? 3 : 0;
}
int mode() {
    static const int m = compute_mode();
    return m;
}

// FLE 2.1 W8: the widest ubatch Basalt takes follows the draft length (n_rs_seq + 1 rows with rs_replay, at most the library's 8); up to 2.0 it stayed at 4,
// so --spec-draft-n-max > 3 fell back to FLE's graph for every window.  FLE_BASALT_MAXWIN overrides (1..8).
int max_win_of(const llama_context & lctx) {
    int w = lctx.cparams.n_rs_seq != 0 && lctx.cparams.rs_replay ? std::max(1, std::min(8, (int) lctx.cparams.n_rs_seq + 1)) : 4;
    if (const char * mw = std::getenv("FLE_BASALT_MAXWIN")) {
        w = std::max(1, std::min(8, std::atoi(mw)));
    }
    return w;
}

struct step_rec {
    int64_t pos;
    int32_t tok, fle_top1, bas_top1;
    double  kl, gap, margin;
    int     top10;
};

struct shadow_state {
    const void *        ctx_key = nullptr;       // the llama_context the shadow works for (one context per process)
    fle_basalt_ctx *    bctx = nullptr;
    bool                broken = false;          // a failure disabled the shadow (message printed once)
    bool                inited = false;
    int                 n_vocab = 0;
    // between pre and post
    bool                pending = false;
    int64_t             pending_pos = -1;
    std::vector<int32_t> ple_idx;                // PLE rows of the last set_input
    // buffers
    std::vector<float>  fle_logits, bas_logits, embd_row, ple_row;
    std::vector<uint8_t> row_tmp;
    std::vector<fle_basalt_tensor> tensors;
    // results
    FILE *              log = nullptr;
    std::vector<step_rec> recs;
    uint64_t            n_skipped = 0;
    double              ms_pre = 0, ms_post = 0;
    std::mutex          mu;
    bool                summary_done = false;
    // S2b (replace mode)
    int64_t             own_pos = -1;            // >= 0: Basalt owns the sequence state (GDN, conv, PLE history); its COMMITTED state holds the tokens 0..own_pos-1
    llama_memory_hybrid_idx * own_mem = nullptr;
    ggml_backend_sched_t sched = nullptr;
    uint64_t            n_replaced = 0, n_handover = 0, n_writeback = 0, n_fallback = 0, n_released_other = 0, n_dumps = 0;
    double              ms_run = 0, ms_hand = 0, ms_wb = 0;
    // S4: windows
    int                 win_n = 0;               // rows of the open (uncommitted) window: positions own_pos .. own_pos + win_n - 1
    int                 win_cut = -1;            // seq_rm announced a cut inside the window: rows kept (-1: none announced)
    int                 last_rs_pend = 0;        // rs_pend of the recurrent cell seen by the last build_cells
    int                 n_pre = 0;               // rows FLE left pending (rs_replay) that the next window recomputes in front of its own rows (set by the hand-over)
    bool                replay = false;          // FLE's recurrent rows are in rs_replay layout
    int                 n_pend = 0;              // columns pending in that layout (n_rs_seq + 1)
    int                 max_win = 4;             // widest ubatch Basalt takes (FLE_BASALT_MAXWIN, <= 4)
    // S6: after a wait_abort (FLE_BASALT_E_WAIT) FLE computes FLE_BASALT_WAIT_PAUSE ubatches (default 64) before the next hand-over
    int                 wait_pause = 64;
    int                 pause = 0;
    uint64_t            n_wait = 0, n_paused = 0;
    uint64_t            n_other_seq = 0;         // S6: ubatches of another sequence (--parallel > 1), left to FLE
    uint64_t            n_t1_fle = 0;            // S6: in-place T = 1 steps with rs_replay, left to FLE
    uint64_t            n_split = 0;             // FLE 2.1 W8b: hand-overs with pending rows + window > 8 rows, run as two windows
    const llama_model * model_key = nullptr;     // the target model (40 trunk layers)
    // the last two ubatches of the context (tokens, first position, PLE rows) for the rows FLE left pending
    struct ub_rec { std::vector<int32_t> tok; int64_t pos0 = -1; std::vector<int32_t> ple; };
    ub_rec              cur, prev;
    // Marble MoE (FLE_BASALT_MOE_CACHE=1): Basalt reads the cached experts from FLE's banks and stages its misses itself
    llama_moe_cache *           mc = nullptr;
    int                         mc_layers = 0;   // layers whose experts are in host memory (FLE's MoE cache)
    fle_basalt_moecache_ctl *   mc_ctl = nullptr;
    ggml_backend_buffer_t       mc_buf = nullptr;
    uint64_t                    mc_gen = 0;      // generation of FLE's cache at the last mirror
    std::deque<std::string>     mc_names;        // names of the extra table entries (stable addresses)
    std::string                 mc_msg;          // start line of the MoE cache path, printed after a successful init
    std::unordered_set<const ggml_tensor *> mc_host; // host experts of the layers Basalt reads from the cache
    fle_basalt_banks_return_t   mc_return = nullptr; // FLE_BASALT_PROMPT_LEIHE: brings back the slots the prompt chain borrowed
    uint64_t                    mc_fills = 0, mc_mirrors = 0;
    fle_mh::pool *              mh = nullptr;    // Marble V5c (FLE_BASALT_MOE_HYBRID=1, LOSSY): CPU pool for Basalt's thin misses; never freed
    std::vector<float>  embd_rows, ple_rows;     // [rows][2048]
    // FLE_BASALT_PROMPT_PIN: the rows of the prompt chain's ubatches in page-locked memory ([pin_rows][2048] embedding, then PLE).  Never freed: CUDA may be gone before this object
    ggml_backend_buffer_t pin_buf = nullptr;
    size_t              pin_rows = 0;
    bool                pin_off = false;
    // FLE_BASALT_PROMPT_VORAUS: the rows behind the current prompt ubatch, filled into a second buffer of the same kind while the chain computes it; the ubatch that finds
    // its rows there takes the buffer (the two change places)
    struct voraus_t {
        ggml_backend_buffer_t buf = nullptr;        // never freed, as pin_buf
        size_t              rows = 0;
        bool                off = false;            // no memory for the second buffer
        bool                an = false;             // the server announces prompts (llama_fle_prompt_next)
        std::vector<int32_t> wunsch;                // the tokens of the prompt, index = position (sequence 0)
        int64_t             start = -1;             // >= 0: the job for the rows from this position on is due
        const llama_model * model = nullptr;
        int                 rows_max = 0;
        // the job: written before the thread starts, idx and the rows by the thread
        std::thread         th;
        std::atomic<bool>   ok{false};
        std::vector<int32_t> tok, idx;              // tokens of the rows, their PLE rows
        int64_t             pos0 = -1;              // -1: nothing prepared
        int                 n = 0;
        uint64_t            id = 0;                 // name of these rows (fle_basalt_prompt_args::embd_id)
        uint64_t            id_up = 0;              // rows with this name went up beside the last chain (FLE_BASALT_PROMPT_NEXT)
        uint64_t            n_job = 0, n_take = 0, n_miss = 0;
        double              ms_wait = 0;
    } vor;
    // whose embedding rows the first buffer (pin_buf) holds: the tokens, the position of row 0 (FLE_BASALT_MTP_ROWS)
    std::vector<int32_t> pin_tok;
    int64_t             pin_pos0 = -1;
    uint64_t            pin_id = 0;              // their name for the library, never used twice (0: none)
    uint64_t            row_ids = 0;             // names given so far
    uint64_t            n_win = 0, n_win_rows = 0, n_commit = 0, n_commit_cut = 0, n_handover_pend = 0, n_win_skip = 0;
    bool                prompt = false;          // Prefill S0: the current ubatch is a prompt ubatch Basalt takes (FLE_BASALT_PROMPT=1)
    uint64_t            n_prompt = 0, n_prompt_rows = 0, n_prompt_win = 0;
    uint64_t            n_prompt_save = 0;       // FLE_PROMPT_SCHNITTFREI: states of checkpoints saved inside prompt ubatches
    bool                prompt_chain_off = false;
    bool                prompt_chain_ok = false; // the library's prompt chain exists (a prompt ubatch ran through it)
    bool                prompt_big_seen = false;
    struct ple_job_t {
        std::vector<std::thread> th;
        std::atomic<bool> ok{true};
    } ple_job;                                      // stage 1b: the PLE rows' threads of the current prompt ubatch
    double              ms_prompt_rows = 0;         // host rows of the prompt ubatches (embedding, PLE)
    bool                prompt_all = false;         // stage 1b: the current prompt ubatch has every row an output (logits of all rows from the chain's head)   // stage 1b: the library's prompt chain does not take this model (FLE_BASALT_E_NOT_IMPL)
    bool                prompt_tail = false;   // the ubatch is the last few rows of a prompt (FLE_BASALT_PROMPT_TAIL)
    double              ms_prompt = 0;
    uint64_t            n_commit_early = 0;      // V2w: commits issued at the seq_rm after the acceptance (FLE_BASALT_COMMIT_NEBEN)
    double              ms_commit = 0;
    double              ms_sync = 0, ms_rows = 0, ms_lib = 0, ms_pre_hook = 0;   // where the time of a replaced ubatch goes (replace_run: sync with FLE's queue, host rows, the library call; pre-hook total)
    // V2f (FLE_BASALT_KAND, FLE_BASALT_KOPF): candidate lists of the last replaced ubatch (valid for the ubatch that just ran; every process_ubatch clears them)
    const void *        kand_ctx = nullptr;
    int32_t             kand_n = 0;              // candidates per row (0 = no lists)
    int64_t             kand_rows = 0;
    uint32_t            kand_bad = 0;            // bit j: row j held a NaN logit, its list is not valid
    std::vector<int32_t> kand_ids;               // [rows][kand_n]
    std::vector<float>  kand_vals;               // [rows][kand_n]
    const void *        rows_ctx = nullptr;      // FLE_BASALT_VHEAD: the context whose logits tensor rows_dst still lacks the whole rows of its last window
    float *             rows_dst = nullptr;
    uint64_t            n_kand_win = 0, n_kand_rows = 0, n_kand_flush = 0, n_kand_pruef_rows = 0, n_kand_pruef_diff = 0, n_kand_nan = 0;

    ~shadow_state();
    void summary(const char * why);
};

shadow_state g;

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Basalt switched off by a failure: give its device memory back (weights, arena, MTP layer). Without this the 472 MiB of weights stayed
// allocated after a failed hand-over and FLE's next allocations ran out (MARBLE-16GB-FIX, Befund 3). Only once Basalt owns no state:
// a window Basalt owns is written back first (release_ownership), so the call waits for that and runs from the next pre-hook.
void mc_before_banks();
void release_broken() {
    if (!g.broken || g.bctx == nullptr || g.own_pos >= 0) {
        return;
    }
    mc_before_banks();   // the library goes: slots its prompt chain borrowed come back now
    const fle_basalt_api * api = fle_basalt_get();
    if (api == nullptr || api->shutdown == nullptr) {
        return;
    }
    const char * gpu_env = std::getenv("FLE_BASALT_GPU");
    const int gpu = gpu_env != nullptr ? std::atoi(gpu_env) : 0;
    uint64_t f0 = 0, f1 = 0, tot = 0;
    if (g.sched != nullptr) {
        ggml_backend_sched_synchronize(g.sched);   // FLE's queued work that may still read cells Basalt wrote
    }
    if (api->mem_info) api->mem_info(gpu, &f0, &tot);
    api->shutdown(g.bctx);                          // the library syncs the device first and clears CUDA's last error afterwards
    g.bctx = nullptr;                               // the MTP paths test g.bctx before every call
    if (api->mem_info) api->mem_info(gpu, &f1, &tot);
    std::fprintf(stderr, "fle-basalt shadow: Basalt released, %.1f MiB device memory given back\n", ((double) f1 - (double) f0) / 1048576.0);
}

void fail_once(const std::string & s) {
    if (!g.broken) {
        std::fprintf(stderr, "fle-basalt shadow: %s; the shadow is switched off, FLE goes on alone\n", s.c_str());
    }
    g.broken = true;
    release_broken();
}

// a ubatch the shadow does not follow (counted by reason; the first of each reason is printed)
void skip(const char * reason) {
    static std::map<std::string, uint64_t> seen;
    ++g.n_skipped;
    if (++seen[reason] <= 2) {
        std::fprintf(stderr, "fle-basalt shadow: ubatch skipped (%s)%s\n", reason, seen[reason] == 2 ? " [further ones of this reason are only counted]" : "");
    }
}

const llama_kv_cache::kv_layer * find_layer(const llama_kv_cache * kv, int il) {
    for (const auto & l : kv->layers) {
        if ((int) l.il == il) {
            return &l;
        }
    }
    return nullptr;
}

// the tensors of the model by name, as the weight test hands them to the library
// Marble MoE (FLE_BASALT_MOE_CACHE=1, 14.12.2026): the layers whose experts FLE's MoE cache holds (--cpu-moe / -ncmoe with --moe-cache-mib)
// are read by Basalt from the cache's banks; a miss is staged by the device into a slot of the group from the page-locked host experts
// (FLE_MOE_PINNED=1).  FLE's LRU stays the owner of the slots: before a window FLE mirrors its slot maps if its own graph changed them,
// after a window it applies Basalt's fills.  Lossless: the expert kernels read the same bytes as with all experts in VRAM.
// Returns the extra table entries to append (empty: off).  Needs replace mode, a cache without CPU misses, all 40 trunk layers cached.
std::vector<fle_basalt_tensor> mc_setup(llama_context & lctx) {
    std::vector<fle_basalt_tensor> extra;
    if (!env_is("FLE_BASALT_MOE_CACHE", "1")) {
        return extra;
    }
    auto * mc = const_cast<llama_moe_cache *>(lctx.get_moe_cache());
    if (mode() != 2 || mc == nullptr) {
        std::fprintf(stderr, "fle-basalt moe-cache: FLE_BASALT_MOE_CACHE=1 needs FLE_BASALT=1 and FLE's MoE cache (--moe-cache-mib with --cpu-moe/-ncmoe): off\n");
        return extra;
    }
    if (std::getenv("FLE_MOE_CACHE_PREFETCH") != nullptr && std::atoi(std::getenv("FLE_MOE_CACHE_PREFETCH")) > 0) {
        std::fprintf(stderr, "fle-basalt moe-cache: FLE_MOE_CACHE_PREFETCH is on (uploads on a side stream Basalt does not wait for): off\n");
        return extra;
    }
    constexpr int n_layer = 40, n_expert = 256;
    std::vector<llama_moe_cache_basalt_layer> info(n_layer);
    std::vector<bool> cached(n_layer, false);
    int n_cached = 0;
    std::unordered_map<std::string, const ggml_tensor *> tmap;
    for (const auto & kv : llama_internal_get_tensor_map(&lctx.model)) {
        tmap[kv.first] = kv.second;
    }
    for (int il = 0; il < n_layer; ++il) {
        if (mc->basalt_layer(il, info[il])) {
            cached[il] = true;
            ++n_cached;
            continue;
        }
        // not cached: fine if the layer's experts are in VRAM (-ncmoe N keeps the other layers there), else Basalt cannot read them
        bool host = true;
        for (const char * part : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) {
            const auto it = tmap.find("blk." + std::to_string(il) + "." + part + ".weight");
            host = host && !(it != tmap.end() && it->second != nullptr && it->second->buffer != nullptr && !ggml_backend_buffer_is_host(it->second->buffer));
        }
        if (host) {
            std::fprintf(stderr, "fle-basalt moe-cache: the host experts of layer %d are not in FLE's MoE cache in a form Basalt reads (fused gate_up or --moe-cache-cpu-share > 0): off\n", il);
            return extra;
        }
    }
    if (n_cached == 0) {
        std::fprintf(stderr, "fle-basalt moe-cache: no layer in FLE's MoE cache: off\n");
        return extra;
    }
    int il_first = 0;
    while (!cached[il_first]) {
        ++il_first;
    }
    // the device stages misses from the host experts: they must be in a GPU's page-locked host buffer (FLE_MOE_PINNED=1). Checked here, so a
    // missing pin says so plainly instead of failing Basalt's init later (14.12.2026: with mmap the loader had demoted CUDA_Host to CPU_Mapped)
    for (int il = 0; il < n_layer; ++il) {
        if (!cached[il]) {
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            const ggml_tensor * h = info[il].host[k];
            ggml_backend_buffer_type_t hb = h != nullptr && h->buffer != nullptr ? ggml_backend_buffer_get_type(h->buffer) : nullptr;
            ggml_backend_dev_t hd = hb != nullptr ? ggml_backend_buft_get_device(hb) : nullptr;
            if (hb == nullptr || hd == nullptr || hb != ggml_backend_dev_host_buffer_type(hd)) {
                std::fprintf(stderr, "fle-basalt moe-cache: the host experts of layer %d (%s) are in %s, not in a GPU's page-locked host buffer "
                                     "(FLE_MOE_PINNED=1 missing, or no GPU host buffer): off\n",
                             il, h != nullptr ? h->name : "?", hb != nullptr ? ggml_backend_buft_name(hb) : "no buffer");
                return extra;
            }
        }
    }
    // the device's staging needs a slot for every expert one layer selects in a window: 8 rows x top-8 = 64 per group (fle_weights.cu,
    // build_experts_cached). Checked here too, so a small cache says which layer and how many slots instead of failing Basalt's init
    for (int il = 0; il < n_layer; ++il) {
        if (cached[il] && info[il].n_slots < 64) {
            std::fprintf(stderr, "fle-basalt moe-cache: the group of layer %d has %d slots in FLE's MoE cache, Basalt's staging needs 64 "
                                 "(8 rows x top-8); give --moe-cache-mib more: off\n", il, (int) info[il].n_slots);
            return extra;
        }
    }
    const int32_t n_words = mc->basalt_slot_words();
    const uint32_t log_cap = std::getenv("FLE_BASALT_PROMPT_CHECK") != nullptr ? 1u << 20 : 8192u;   // the check runs hundreds of windows inside one call
    const size_t bytes = sizeof(fle_basalt_moecache_ctl) + 4ull * ((size_t) n_layer * n_expert + (size_t) n_words + 2ull * log_cap);
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(info[il_first].bank[0]->buffer));
    ggml_backend_buffer_type_t hbt = dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    ggml_backend_buffer_t buf = hbt != nullptr ? ggml_backend_buft_alloc_buffer(hbt, bytes) : nullptr;
    if (buf == nullptr) {
        std::fprintf(stderr, "fle-basalt moe-cache: no page-locked host buffer of %zu bytes for the control block: off\n", bytes);
        return extra;
    }
    auto * ctl = (fle_basalt_moecache_ctl *) ggml_backend_buffer_get_base(buf);
    std::memset(ctl, 0, bytes);
    ctl->magic = FLE_BASALT_MOECACHE_MAGIC;
    ctl->n_layer = n_layer;
    ctl->n_expert = n_expert;
    ctl->n_slot_words = (uint32_t) n_words;
    ctl->log_cap = log_cap;
    int32_t * res_src = (int32_t *) (ctl + 1);
    mc->basalt_export(res_src, n_layer, n_expert, res_src + (size_t) n_layer * n_expert);
    ctl->gen = 1;
    ctl->gen_seen = 0;
    g.mc = mc;
    g.mc_layers = n_cached;
    g.mc_ctl = ctl;
    g.mc_buf = buf;
    g.mc_gen = mc->basalt_generation();
#if defined(__linux__)
    if (const fle_basalt_api * api = fle_basalt_get(); api != nullptr && api->handle != nullptr) {
        g.mc_return = (fle_basalt_banks_return_t) dlsym(api->handle, "fle_basalt_banks_return");
    }
#endif
    if (g.mc_return != nullptr) {
        llama_moe_cache_before_banks = mc_before_banks;
        ctl->reserved[FLE_BASALT_MOECACHE_ASKS] = 1;
    }
    auto add = [&](const std::string & name, const void * data, int32_t type, int64_t n0, int64_t n1, int64_t n2, uint64_t nb) {
        g.mc_names.push_back(name);
        fle_basalt_tensor f{};
        f.name = g.mc_names.back().c_str();
        f.data = data;
        f.type = type;
        f.ne[0] = n0; f.ne[1] = n1; f.ne[2] = n2; f.ne[3] = 1;
        f.nbytes = nb;
        extra.push_back(f);
    };
    add("fle.moecache.ctl", ctl, 0, (int64_t) bytes, 1, 1, bytes);
    static const char * part[3] = {"gate", "up", "down"};
    for (int il = 0; il < n_layer; ++il) {
        if (!cached[il]) {
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            const ggml_tensor * b = info[il].bank[k];
            add("fle.moecache.blk." + std::to_string(il) + "." + part[k], b->data, (int32_t) b->type, info[il].own_off, info[il].n_slots, info[il].group,
                ggml_nbytes(b));
            g.mc_host.insert(info[il].host[k]);
        }
    }
    // Marble V5c, Basalt side (LOSSY, default off): thin misses computed by a CPU pool from the host experts instead of staged over the bus
#if defined(GGML_BACKEND_DL)
    if (env_is("FLE_BASALT_MOE_HYBRID", "1")) {
        std::fprintf(stderr, "fle-basalt moe-hybrid: not available in this build (CPU backend loaded at run time), stays off\n");
    }
    if (false) {
#else
    if (env_is("FLE_BASALT_MOE_HYBRID", "1")) {
#endif
        const uint32_t max_tok = 8, max_ent = FLE_BASALT_MOEHYBRID_MAX_ENT;
        const int n_embd = (int) info[il_first].host[0]->ne[0], n_ff = (int) info[il_first].host[0]->ne[1];
        const size_t hb = fle_mh::box_bytes(n_embd, max_tok, max_ent);
        ggml_backend_buffer_t bb = ggml_backend_buft_alloc_buffer(hbt, hb);
        if (bb == nullptr) {
            std::fprintf(stderr, "fle-basalt moe-hybrid: no page-locked host buffer of %zu bytes for the job box: off\n", hb);
        } else {
            auto * box = (fle_basalt_moehybrid_box *) ggml_backend_buffer_get_base(bb);
            auto * P = new fle_mh::pool();
            const char * er = std::getenv("FLE_BASALT_MOE_HYBRID_ROWS");
            const char * et = std::getenv("FLE_BASALT_MOE_HYBRID_TIMEOUT_US");
            const char * en = std::getenv("FLE_BASALT_MOE_HYBRID_THREADS");
            const char * es = std::getenv("FLE_BASALT_MOE_HYBRID_SPIN_US");
            fle_mh::init(*P, box, n_embd, n_ff, max_tok, max_ent, er ? (uint32_t) std::max(0, std::atoi(er)) : 0u,
                         et ? (uint32_t) std::max(1000, std::atoi(et)) : 200000u);
            P->n_thr = en ? std::max(1, std::min(32, std::atoi(en))) : 6;
            P->spin_us = es ? std::max(0, std::atoi(es)) : 3000;
            std::string cores_txt;   // within the process affinity (taskset, booking), not blindly the env's cores
            P->cores = fle_mh::fit_cores(fle_mh::parse_cores(std::getenv("FLE_MOE_HYBRID_CORES")), P->n_thr, cores_txt);
            P->L.resize(n_layer);
            for (int il = 0; il < n_layer; ++il) {
                if (!cached[il]) {
                    continue;
                }
                for (int k = 0; k < 3; ++k) {
                    const ggml_tensor * t = info[il].host[k];
                    P->L[il].d[k] = (const uint8_t *) t->data;
                    P->L[il].nb1[k] = t->nb[1];
                    P->L[il].nb2[k] = t->nb[2];
                    P->L[il].t[k] = t->type;
                }
                if (info[il].host[0]->ne[0] != n_embd || info[il].host[0]->ne[1] != n_ff || info[il].host[2]->ne[0] != n_ff || info[il].host[2]->ne[1] != n_embd) {
                    std::fprintf(stderr, "fle-basalt moe-hybrid: layer %d has other expert shapes: off\n", il);
                    delete P;
                    P = nullptr;
                    break;
                }
            }
            if (P != nullptr) {
                fle_mh::start(P);
                g.mh = P;
                add("fle.moehybrid.box", box, 0, (int64_t) hb, 1, 1, hb);
                std::fprintf(stderr, "fle-basalt moe-hybrid: pool started (%d CPU threads%s%s), box handed to Basalt's init\n",
                             P->n_thr, P->cores.empty() ? "" : " on cores ", cores_txt.c_str());
                // the "LOSSY on" line (fle_ab "beleg") only after Basalt's init succeeded, like the moe-cache line below
                char hmsg[512];
                std::snprintf(hmsg, sizeof(hmsg), "fle-basalt moe-hybrid: LOSSY on (FLE_BASALT_MOE_HYBRID=1): misses of at most %u rows (0 = any) computed by %d CPU threads%s%s (not bit-equal: Q8_K activation)\n",
                              box->max_rows, P->n_thr, P->cores.empty() ? "" : " on cores ", cores_txt.c_str());
                g.mc_msg += hmsg;
            }
        }
    }
    // printed only after Basalt's init succeeded (fle_basalt_shadow_init): the line is the proof that Basalt decodes from the cache (fle_ab "beleg")
    char msg[256];
    std::snprintf(msg, sizeof(msg), "fle-basalt moe-cache: Basalt reads the experts of %d layers from FLE's MoE cache (%d slot words, %.1f KiB control block); misses staged on the device\n",
                  n_cached, n_words, bytes / 1024.0);
    g.mc_msg += msg;
    std::fprintf(stderr, "fle-basalt moe-cache: %d layers from FLE's MoE cache handed to Basalt's init\n", n_cached);
    return extra;
}

// FLE's own graph is about to read the banks of its MoE cache: slots the prompt chain borrowed (FLE_BASALT_PROMPT_LEIHE) get their experts back first
void mc_before_banks() {
    if (g.mc_ctl == nullptr || g.bctx == nullptr || g.mc_return == nullptr || g.mc_ctl->reserved[FLE_BASALT_MOECACHE_LENT] == 0) {
        return;
    }
    if (g.mc_return(g.bctx) != FLE_BASALT_OK) {
        const fle_basalt_api * api = fle_basalt_get();
        std::fprintf(stderr, "fle-basalt moe-cache: FATAL: the slots lent to the prompt chain did not come back: %s\n", api != nullptr && api->last_error ? api->last_error() : "?");
        std::abort();
    }
}

// before a window: mirror FLE's slot maps when FLE's own graph changed them
void mc_before_window() {
    if (g.mc == nullptr) {
        return;
    }
    const uint64_t gen = g.mc->basalt_generation();
    if (gen != g.mc_gen) {
        int32_t * res_src = (int32_t *) (g.mc_ctl + 1);
        g.mc->basalt_export(res_src, (int32_t) g.mc_ctl->n_layer, (int32_t) g.mc_ctl->n_expert, res_src + (size_t) g.mc_ctl->n_layer * g.mc_ctl->n_expert);
        g.mc_ctl->gen++;
        g.mc_gen = gen;
        g.mc_mirrors++;
    }
    if (g.mh != nullptr) {
        fle_mh::window_begin(g.mh);   // V5c: the pool polls the box during the window
    }
}

// after a window (also one that ended in a wait_abort): FLE's LRU learns the slots Basalt filled
void mc_after_window() {
    if (g.mc == nullptr) {
        return;
    }
    fle_basalt_moecache_ctl * c = g.mc_ctl;
    if (g.mh != nullptr) {
        fle_mh::window_end(g.mh);
    }
    if (c->log_over != 0 || c->stage_err != 0) {
        std::fprintf(stderr, "fle-basalt moe-cache: FATAL: %s (fills %u, stage errors %u): FLE's slot maps no longer match the banks\n",
                     c->log_over ? "more fills than the log holds" : "a miss found no slot", c->n_stage_total, c->stage_err);
        std::abort();
    }
    const int32_t * log = (const int32_t *) (c + 1) + (size_t) c->n_layer * c->n_expert + c->n_slot_words;
    for (uint32_t i = 0; i < c->log_n; ++i) {
        g.mc->basalt_assign(log[2 * i], log[2 * i + 1]);
    }
    g.mc_fills += c->log_n;
    c->log_n = 0;
}

// fp4 variant: blk.N.ffn_{gate,up,down}_exps.scale, the matrix scales of NVFP4 experts; the library copies them wherever they are.  One left out
// of the table because it lies in host memory would count as 1.0 there and give wrong outputs without a message
bool is_expert_scale(const std::string & name) {
    static const std::string end = "_exps.scale";
    return name.size() > end.size() && name.compare(name.size() - end.size(), end.size(), end) == 0;
}

bool shadow_init(llama_context & lctx) {
    const fle_basalt_api * api = fle_basalt_get();
    if (api == nullptr) {
        fail_once("FLE_BASALT=schatten but libfle-basalt.so is not loaded");
        return false;
    }
    if (api->shadow_handover == nullptr || api->shadow_step == nullptr) {
        fail_once("the library has no shadow functions");
        return false;
    }
    const llama_model & model = lctx.model;
    if (model.arch != LLM_ARCH_QWEN4EXP) {
        fail_once("model is not qwen4exp");
        return false;
    }
    g.n_vocab = (int) model.vocab.n_tokens();
    if (g.n_vocab != kVocab) {
        fail_once("n_vocab != 248320");
        return false;
    }
    g.replay = lctx.cparams.n_rs_seq != 0 && lctx.cparams.rs_replay;
    g.n_pend = g.replay ? (int) lctx.cparams.n_rs_seq + 1 : 0;
    if (lctx.cparams.n_rs_seq != 0 && !lctx.cparams.rs_replay) {
        fail_once("n_rs_seq != 0 without rs_replay (one state snapshot per row): not supported; use rs_replay (the production profile) or no MTP draft");
        return false;
    }
    if (g.replay && (mode() != 2 || api->window_run == nullptr || api->window_commit == nullptr)) {
        fail_once("n_rs_seq != 0 (rs_replay) needs FLE_BASALT=1 and a library with the window functions (API version 4)");
        return false;
    }
    g.max_win = max_win_of(lctx);
    if (const char * wp = std::getenv("FLE_BASALT_WAIT_PAUSE")) {
        g.wait_pause = std::max(0, std::atoi(wp));
    }
    std::fprintf(stderr, "fle-basalt shadow: n_rs_seq = %u, rs_replay = %d (%s), windows up to %d rows\n", lctx.cparams.n_rs_seq, (int) lctx.cparams.rs_replay,
                 g.replay ? "cache_s is the state before the pending rows" : "cache_s is the current state", g.max_win);
    const auto & tmap = llama_internal_get_tensor_map(&model);
    size_t n_host = 0, n_extra = 0;
    const std::vector<fle_basalt_tensor> mc_extra = mc_setup(lctx);   // Marble MoE: empty unless FLE_BASALT_MOE_CACHE=1
    for (const auto & kv : tmap) {
        const ggml_tensor * t = kv.second;
        if (t == nullptr || t->data == nullptr || t->buffer == nullptr) {
            continue;
        }
        if (ggml_backend_buffer_is_host(t->buffer)) {
            ++n_host;
            if (kv.first != "token_embd.weight" && !is_expert_scale(kv.first) && g.mc_host.count(t) == 0) {
                continue;
            }
        }
        if (t->extra != nullptr) {
            ++n_extra;
            continue;
        }
        fle_basalt_tensor f{};
        f.name = kv.first.c_str();
        f.data = t->data;
        f.type = (int32_t) t->type;
        for (int k = 0; k < 4; ++k) {
            f.ne[k] = t->ne[k];
        }
        f.nbytes = ggml_nbytes(t);
        g.tensors.push_back(f);
    }
    g.tensors.insert(g.tensors.end(), mc_extra.begin(), mc_extra.end());
    fle_basalt_model_ptrs mp{};
    mp.tensors = g.tensors.data();
    mp.n_tensors = (int64_t) g.tensors.size();
    fle_basalt_hparams hp{};
    hp.n_embd = 2048; hp.n_head = 16; hp.n_gdn_v_head = 32; hp.n_idx_dim = 128; hp.n_ff_exp = 512; hp.n_hc_lowrank = 256;
    hp.n_layer = 40; hp.n_expert = 256; hp.n_expert_used = 8;
    const char * gpu_env = std::getenv("FLE_BASALT_GPU");
    const int gpu = gpu_env != nullptr ? std::atoi(gpu_env) : 0;
    const int64_t n_cells = (int64_t) lctx.cparams.n_ctx;
    uint64_t f0 = 0, f1 = 0, tot = 0;
    if (api->mem_info) api->mem_info(gpu, &f0, &tot);
    const int rc = api->init(&hp, &mp, n_cells, gpu, &g.bctx);
    if (api->mem_info) api->mem_info(gpu, &f1, &tot);
    if (rc != FLE_BASALT_OK || g.bctx == nullptr) {
        fail_once(std::string("fle_basalt_init failed (") + std::to_string(rc) + "): " + (api->last_error ? api->last_error() : "?"));
        return false;
    }
    std::fprintf(stderr, "fle-basalt shadow: Basalt weights built from %zu FLE tensors (%zu host, %zu with extra skipped), %.1f MiB device memory, arena for %lld cells\n",
                 g.tensors.size(), n_host, n_extra, ((double) f0 - (double) f1) / 1048576.0, (long long) n_cells);
    if (api->check_handover) {
        char msg[256] = {0};
        const int r2 = api->check_handover(gpu, msg, sizeof(msg));
        std::fprintf(stderr, "fle-basalt shadow: %s%s\n", r2 == FLE_BASALT_OK ? "" : "CHECK FAILED: ", msg);
        if (r2 != FLE_BASALT_OK) {
            fail_once("hand-over kernel check failed");
            return false;
        }
    }
    g.fle_logits.resize(kVocab);
    g.bas_logits.resize(kVocab);
    g.embd_row.resize(kEmbd);
    g.ple_row.resize(kEmbd);
    g.embd_rows.resize((size_t) 16 * kEmbd);   // FLE 2.1 W8b: pending rows (<= 8) + window (<= 8)
    g.ple_rows.resize((size_t) 16 * kEmbd);
    if (const char * lp = std::getenv("FLE_BASALT_SCHATTEN_LOG")) {
        g.log = std::fopen(lp, "w");
        if (g.log) {
            std::fprintf(g.log, "# pos token fle_top1 basalt_top1 same_top1 kl_fle_basalt top10_overlap fle_gap_top1_top2 basalt_margin_of_fle_top1\n");
        }
    }
    if (!g.mc_msg.empty()) {
        std::fputs(g.mc_msg.c_str(), stderr);   // Marble MoE: only now is Basalt known to read the cache
    }
    g.inited = true;
    return true;
}

} // namespace

bool fle_basalt_hooks_requested() {
    return mode() != 0;
}

void fle_basalt_note_ple_rows(const int32_t * idx, size_t n) {
    g.ple_idx.assign(idx, idx + n);
    if (!g.cur.tok.empty()) {
        g.cur.ple.assign(idx, idx + n);   // S4: kept with the tokens of the ubatch (the rows FLE leaves pending are recomputed by the next window)
    }
}

namespace {

// FLE's cell pointers of the sequence 0 for the hand-over / write-back.  0 = ok, 1 = this ubatch is skipped (reason in `why`), 2 = a fatal mismatch (`why`).
// full: also check that the sequence is 0..pos-1 with cell index = position (O(pos)) and that the recurrent cell is the state before `pos`.
int build_cells(llama_memory_hybrid_idx * hy, int64_t pos, bool full, fle_basalt_cells & cells, int & rs_cell, std::string & why) {
    llama_kv_cache *         kv = hy->get_mem_attn();
    llama_kv_cache *         ki = hy->get_mem_idx();
    llama_memory_recurrent * rc = hy->get_mem_recr();
    // prefill stage 1b: a prompt from position 0 hands over the state of no token (the library zeroes its arena); the sequence holds no cell yet
    const bool empty = full && pos == 0;
    if (empty && kv->seq_pos_max(0) >= 0) {
        why = "position 0 but the sequence holds cells";
        return 1;
    }
    // the next rows lie at their positions only if nobody else holds cells of this stream (replace_run checks the same after the memory was applied, when it is too late to turn back)
    if (full && (kv->v_cells[0].get_used() != (uint32_t) pos || (ki != nullptr && ki->v_cells[0].get_used() != (uint32_t) pos))) {
        why = "the cache holds cells of another sequence";
        return 1;
    }
    if (full && !empty) {
        if (kv->seq_pos_min(0) != 0 || kv->seq_pos_max(0) != pos - 1) {   // the attention cells hold the whole sequence (the recurrent cell only its last position)
            why = "sequence positions are not 0..pos-1";
            return 1;
        }
        // cell index == position (fresh sequence, no shift): the check is the contract of the hand-over
        if (kv->v_cells.size() != 1) {
            why = "more than one KV stream";
            return 2;
        }
        const llama_kv_cells & cl = kv->v_cells[0];
        for (int64_t i = 0; i < pos; ++i) {
            if (cl.is_empty((uint32_t) i) || cl.pos_get((uint32_t) i) != i) {
                why = "KV cells are not in position order";
                return 1;
            }
        }
    }
    rs_cell = -1;
    for (uint32_t i = 0; i < rc->size; ++i) {
        if (rc->cells[i].has_seq_id(0)) {
            rs_cell = (int) i;
            break;
        }
    }
    if (rs_cell < 0 && empty && rc->size > 0) {
        rs_cell = 0;   // only the row pointers are taken (the library reads no state at position 0); the write-back finds the sequence's own cell later
        g.last_rs_pend = 0;
    } else if (rs_cell < 0) {
        why = "no recurrent cell with the sequence";
        return 1;
    } else {
        g.last_rs_pend = empty ? 0 : (int) rc->cells[rs_cell].rs_pend;
    }
    if (full && !empty && ((!g.replay && rc->cells[rs_cell].rs_pend != 0) || (g.replay && (int) rc->cells[rs_cell].rs_pend > g.n_pend) || rc->cells[rs_cell].pos != pos - 1)) {
        why = "recurrent cell has pending rows (without rs_replay) or is not at pos-1";
        return 1;
    }
    cells = fle_basalt_cells{};
    cells.pos = (int32_t) pos;
    cells.replay = g.replay ? 1 : 0;
    for (int il = 0; il < kNLayer; ++il) {
        if (il % 4 != 3) {   // GDN layer
            ggml_tensor * s = rc->s_l[il];
            ggml_tensor * r = rc->r_l[il];
            if (s == nullptr || r == nullptr || s->data == nullptr || r->data == nullptr) {
                why = "recurrent state tensor missing, layer " + std::to_string(il);
                return 2;
            }
            if (s->ne[0] != 524288 || r->ne[0] != (g.replay ? 8192 * (3 + g.n_pend) : 24576) || s->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32) {
                why = "unexpected recurrent state shape/type, layer " + std::to_string(il);
                return 2;
            }
            cells.s[il] = (const char *) s->data + (size_t) rs_cell * s->nb[1];
            cells.r[il] = (const char *) r->data + (size_t) rs_cell * r->nb[1];
        } else {
            const auto * lk = find_layer(kv, il);
            const auto * li = ki ? find_layer(ki, il) : nullptr;
            if (lk == nullptr || li == nullptr || lk->k == nullptr || lk->v == nullptr || li->k == nullptr) {
                why = "KV/indexer layer missing, layer " + std::to_string(il);
                return 2;
            }
            // S5: f16 caches (Basalt keeps int8-64 K/V in its arena) or q8_0 caches (Basalt reads and writes FLE's q8_0 rows, no K/V in the arena);
            // K, V and the indexer cache (which follows -ctk) all of one type
            const ggml_type kt = lk->k->type;
            if ((kt != GGML_TYPE_F16 && kt != GGML_TYPE_Q8_0) || lk->v->type != kt || li->k->type != kt || lk->k->ne[0] != 512 || lk->v->ne[0] != 512 || li->k->ne[0] != 256) {
                why = "KV/indexer cache is not f16 or q8_0 [512]/[256] of one type, layer " + std::to_string(il) +
                      " (Basalt needs -ctk f16 -ctv f16 or -ctk q8_0 -ctv q8_0, and -fa on)";
                return 2;
            }
            // S5: the Hadamard rotation of quantized caches (attn_rot, on by default): K per head (256), V in blocks of 64; qwen4exp writes the indexer rows
            // unrotated (models/qwen4exp.cpp), so its cache's rotation matrices are never applied
            {
                const int rk = lk->k_rot != nullptr ? (int) lk->k_rot->ne[0] : 0, rv = lk->v_rot != nullptr ? (int) lk->v_rot->ne[0] : 0;
                if ((rk != 0 && rk != 256) || (rv != 0 && rv != 64)) {
                    why = "unexpected Hadamard rotation of the K/V cache (K " + std::to_string(rk) + ", V " + std::to_string(rv) + "), layer " + std::to_string(il);
                    return 2;
                }
                const int32_t rot = (rk != 0 ? 1 : 0) | (rv != 0 ? 2 : 0);
                if (il != 3 && rot != cells.rot) {
                    why = "the K/V rotation differs between layers";
                    return 2;
                }
                cells.rot = rot;
            }
            cells.k[il] = lk->k->data;
            cells.v[il] = lk->v->data;
            cells.idx[il] = li->k->data;
            cells.kv_row_bytes = (int64_t) lk->k->nb[1];
            if ((int64_t) lk->v->nb[1] != cells.kv_row_bytes) {
                why = "K and V rows differ in stride";
                return 2;
            }
            cells.idx_row_bytes = (int64_t) li->k->nb[1];
        }
    }
    ggml_tensor * p = rc->p_l[1];
    if (p == nullptr || p->data == nullptr || p->ne[0] != (g.replay ? 8192 * (9 + g.n_pend) : 73728)) {
        why = "PLE history tensor of layer 1 missing or of unexpected size";
        return 2;
    }
    cells.ple_hist = (const char *) p->data + (size_t) rs_cell * p->nb[1];
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------- S2b replace mode
//
// FLE_BASALT=1: for a decode ubatch with one token (n_tokens == 1, one sequence, no MTP: n_rs_seq == 0) Basalt computes the step INSTEAD of FLE's graph.
//   * FLE still builds the graph (so the logits tensor exists in its compute buffer), sets the inputs (the PLE rows are noted) and applies the memory (cell bookkeeping);
//     only graph_compute is skipped.  Basalt's logits are copied into the graph's logits tensor, so the logits extraction, the sampler and the server see no difference.
//   * Ownership: the first single-token step after anything else hands FLE's state over (as in the shadow, own_pos = pos).  From then on Basalt owns GDN state, conv history
//     and PLE history; K/V, the indexer raw keys and the pooled keys of closed blocks are ALSO written into FLE's f16 cells at every step, so FLE's KV / indexer stay current.
//   * Lazy write-back (the three recurrent pieces only): before FLE computes again (a ubatch that is not a single token), before FLE's memory is changed or serialized
//     (seq_rm, clear, seq_cp, seq_keep, seq_add, seq_div, state_read, state_write: fle_basalt_memory_event), and when a cheap check of the cells fails.
void dump_state(llama_memory_hybrid_idx * hy, int kind);

// ownership back to FLE: Basalt's GDN state, conv history and PLE history go into FLE's recurrent row.  Fatal when Basalt fails (FLE's state would be stale).
// S4: commits the open window with n_keep rows (the library replays them into the state)
void commit_window(int keep, const char * why) {
    const fle_basalt_api * api = fle_basalt_get();
    if (g.win_n <= 0) {
        return;
    }
    if (keep < 0 || keep > g.win_n) {
        std::fprintf(stderr, "fle-basalt replace: FATAL: the open window has %d rows from position %lld, the next position asks to keep %d (%s): a cut that was not announced\n", g.win_n,
                     (long long) g.own_pos, keep, why);
        std::abort();
    }
    const double t0 = now_ms();
    const int r = api->window_commit(g.bctx, keep);
    if (r != FLE_BASALT_OK) {
        std::fprintf(stderr, "fle-basalt replace: FATAL: window commit failed (%d): %s\n", r, api->last_error ? api->last_error() : "?");
        std::abort();
    }
    ++g.n_commit;
    if (keep < g.win_n) {
        ++g.n_commit_cut;
    }
    g.ms_commit += now_ms() - t0;
    g.own_pos += keep;
    g.win_n = 0;
    g.win_cut = -1;
}

// next_pos >= 0: the first position of the ubatch that follows (the open window keeps the rows before it); < 0: keep the whole window
void release_ownership(const char * why, int64_t next_pos = -1) {
    if (g.own_pos < 0) {
        return;
    }
    fle_basalt_state_wait();   // FLE_CKPT_ASYNC: the write-back below overwrites the row the last checkpoint is still being read from
    llama_memory_hybrid_idx * hy = g.own_mem;
    if (g.win_n > 0) {
        const int keep = g.win_cut >= 0 ? g.win_cut : (next_pos >= 0 ? (int) (next_pos - g.own_pos) : g.win_n);
        commit_window(keep, why);
    }
    const int64_t pos = g.own_pos;
    g.own_pos = -1;
    g.own_mem = nullptr;
    const double t0 = now_ms();
    const fle_basalt_api * api = fle_basalt_get();
    fle_basalt_cells cells{};
    int rs_cell = -1;
    std::string msg;
    if (g.sched != nullptr) {
        ggml_backend_sched_synchronize(g.sched);
    }
    const int rb = build_cells(hy, pos, false, cells, rs_cell, msg);
    if (rb == 1) {
        std::fprintf(stderr, "fle-basalt replace: no recurrent row to write back to (%s), ownership dropped (%s)\n", msg.c_str(), why);
        return;
    }
    if (rb != 0) {
        std::fprintf(stderr, "fle-basalt replace: FATAL: cannot find FLE's cells for the write-back: %s\n", msg.c_str());
        std::abort();
    }
    const int r = api->replace_writeback(g.bctx, &cells);
    if (r != FLE_BASALT_OK) {
        std::fprintf(stderr, "fle-basalt replace: FATAL: write-back failed (%d): %s\n", r, api->last_error ? api->last_error() : "?");
        std::abort();
    }
    if (g.replay) {
        // cache_s is the current state again: nothing is pending, nothing can be rolled back (as FLE's own cell after a ubatch it cannot roll back)
        llama_memory_recurrent * rc = hy->get_mem_recr();
        auto & cell = rc->cells[rs_cell];
        cell.rs_pend = 0;
        cell.rs_rep  = 0;
        cell.rs_max  = 0;
    }
    const double dt = now_ms() - t0;
    g.ms_wb += dt;
    if (++g.n_writeback <= 4) {
        std::fprintf(stderr, "fle-basalt replace: lazy write-back of GDN/conv/PLE state at position %lld (%s), %.2f ms\n", (long long) pos, why, dt);
    }
}

// the recurrent row of the sequence (GDN state, conv history per GDN layer, PLE history of layer 1) as floats on the host
void read_state(llama_memory_hybrid_idx * hy, int rs_cell, std::vector<float> & out) {
    llama_memory_recurrent * rc = hy->get_mem_recr();
    out.clear();
    auto put = [&](ggml_tensor * t, size_t nfl) {
        const size_t o = out.size();
        out.resize(o + nfl);
        ggml_backend_tensor_get(t, out.data() + o, (size_t) rs_cell * t->nb[1], nfl * sizeof(float));
    };
    for (int il = 0; il < kNLayer; ++il) {
        if (il % 4 != 3) {
            put(rc->s_l[il], 524288);
            put(rc->r_l[il], 24576);
        }
    }
    put(rc->p_l[1], 73728);
}

// S4: remember the tokens, the first position and (via note_ple_rows) the PLE rows of every ubatch of the target context: the rows FLE leaves pending (rs_replay) are the rows of
// the last ubatch, and the next window recomputes them in front of its own rows.
void record_ubatch(const llama_ubatch & ubatch) {
    g.prev = std::move(g.cur);
    g.cur = shadow_state::ub_rec{};
    if (ubatch.token != nullptr && ubatch.pos != nullptr && ubatch.n_tokens > 0 && ubatch.n_tokens <= 64) {
        g.cur.tok.assign(ubatch.token, ubatch.token + ubatch.n_tokens);
        g.cur.pos0 = ubatch.pos[0];
    }
}

bool mtp_pre(llama_context & lctx, const llama_ubatch & ubatch);                              // V2c, below
void marken_vor(llama_memory_hybrid_idx * hy, int64_t p0, fle_basalt_prompt_args & pa);         // FLE_PROMPT_SCHNITTFREI, below: the states wanted inside the rows of this call
void marken_nach(const fle_basalt_prompt_args & pa);
bool mtp_run(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res);

// Prefill S0 (FLE_BASALT_PROMPT=1, default off): prompt ubatches (more tokens than max_win) go to Basalt too, as committed 8-row windows
// Prefill stage 1b (FLE_BASALT_PROMPT=2): the whole prompt ubatch in one call of the library's prompt chain (fle_basalt_prompt_run); a model the chain does not take
// keeps the S0 windows
bool prompt_s1b() {
    static const bool on = env_is("FLE_BASALT_PROMPT", "2");
    return on;
}
bool prompt_on() {
    static const bool on = [] {
        const bool v = env_is("FLE_BASALT_PROMPT", "1") || prompt_s1b();
        if (v) {
            std::fprintf(stderr, "fle-basalt replace: prefill %s on (FLE_BASALT_PROMPT=%s): prompt ubatches run on Basalt%s\n", prompt_s1b() ? "stage 1b" : "S0",
                         prompt_s1b() ? "2" : "1", prompt_s1b() ? " through its prompt chain" : " as committed 8-row windows");
        }
        return v;
    }();
    return on;
}

// what is on in the context that only FLE's graph computes, for every row: Basalt's kernels read the model's own weights.  nullptr: nothing
const char * nur_fles_graph(const llama_context & lctx) {
    if (lctx.loras != nullptr && !lctx.loras->empty()) {
        return "a LoRA adapter is on";
    }
    for (int il = 0; lctx.cvec != nullptr && il < kNLayer; ++il) {
        if (lctx.cvec->tensor_for(il) != nullptr) {
            return "a control vector is on";
        }
    }
    return nullptr;
}

bool replace_pre(llama_context & lctx, const llama_ubatch & ubatch) {
    if (g.inited && g.ctx_key != &lctx) {
        return fle_basalt_mtp_on() && mtp_pre(lctx, ubatch);   // a second context (the MTP draft): V2c or not ours
    }
    if (!g.inited) {
        auto * hy0 = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
        if (lctx.model.arch != LLM_ARCH_QWEN4EXP || hy0 == nullptr || hy0->get_mem_recr()->is_empty()) {
            return false;   // not the target (an MTP draft context keeps no recurrent layer)
        }
    }
    if (g.model_key == nullptr) {
        g.model_key = &lctx.model;
    }
    if (g.model_key != &lctx.model) {
        return false;
    }
    record_ubatch(ubatch);
    if (!g.inited) {
        g.max_win = max_win_of(lctx);   // FLE 2.1 W8: shadow_init sets the same
    }
    // rows Basalt takes: 1 .. max_win tokens of one sequence, plain tokens, all of them outputs (logits and h rows are written for every row)
    // Prefill S0: a prompt ubatch (more than max_win tokens) with at most its last row an output
    // Prefill stage 1b (FLE_BASALT_PROMPT=2): also from position 0 (the hand-over starts from the state of no token), and also with every row an output (teacher-forced
    // evaluation: the chain's head gives the logits of all rows)
    const bool prompt = prompt_on() && !(prompt_s1b() && g.prompt_chain_off) && (int) ubatch.n_tokens > g.max_win && ubatch.n_seqs == 1 && ubatch.token != nullptr && ubatch.pos != nullptr &&
                        (ubatch.pos[0] > 0 || (prompt_s1b() && ubatch.pos[0] == 0)) && !lctx.cparams.embeddings;
    bool ours = prompt || (ubatch.n_tokens >= 1 && (int) ubatch.n_tokens <= g.max_win && ubatch.n_seqs == 1 && ubatch.token != nullptr && ubatch.pos != nullptr &&
                           ubatch.pos[0] > 0 && !lctx.cparams.embeddings);
    bool prompt_all = false;
    bool tail = false;   // FLE_BASALT_PROMPT_TAIL (default 1): the last few rows of a prompt (2 .. max_win, only the last one with an output) as a prompt window instead of FLE's graph
    if (ours && ubatch.output != nullptr) {
        bool all_out = true, lead_none = true;
        for (int i = 0; i < (int) ubatch.n_tokens; ++i) {
            all_out = all_out && ubatch.output[i] != 0;
            lead_none = lead_none && (i == (int) ubatch.n_tokens - 1 || ubatch.output[i] == 0);
        }
        if (prompt) {
            prompt_all = !lead_none && all_out && prompt_s1b() && !g.prompt_chain_off;
            ours = lead_none || prompt_all;
        } else {
            static const bool tail_on = [] { const char * v = std::getenv("FLE_BASALT_PROMPT_TAIL"); return v == nullptr || *v != '0'; }();
            tail = tail_on && !all_out && lead_none && ubatch.n_tokens >= 2 && prompt_on() && prompt_s1b() && !g.prompt_chain_off && g.inited;
            ours = all_out || tail;
        }
    }
    if (ours) {
        const char * grund = nur_fles_graph(lctx);
        if (grund == nullptr && !lctx.sampling.samplers.empty()) {   // --backend-sampling: the output rows' tokens are drawn in the graph, and nobody reads their logits
            for (int i = 0; grund == nullptr && ubatch.output != nullptr && i < (int) ubatch.n_tokens; ++i) {
                grund = ubatch.output[i] != 0 ? "the target samples in its graph (--backend-sampling)" : nullptr;
            }
        }
        if (grund != nullptr) {
            ours = false;
            static bool told = false;
            if (!told) {
                told = true;
                std::fprintf(stderr, "fle-basalt replace: %s: FLE's own graph computes these rows, slower than Basalt's kernels\n", grund);
            }
        }
    }
    // S6: only sequence 0 (Basalt's cells are those of sequence 0 at cell = position; with --parallel > 1 another slot's sequence is FLE's)
    if (ours) {
        if (ubatch.seq_id == nullptr || ubatch.n_seq_id == nullptr) {
            ours = false;
        } else {
            for (int i = 0; i < (int) ubatch.n_tokens; ++i) {
                if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i][0] != 0) {
                    ours = false;
                    if (++g.n_other_seq <= 3) {   // diagnosis (--parallel > 1): which sequence ids the ubatch carries
                        std::fprintf(stderr, "fle-basalt replace: ubatch of another sequence at row %d of %u: n_seq_id %d, seq_id[0] %d, pos %d\n", i, ubatch.n_tokens,
                                     (int) ubatch.n_seq_id[i], (int) ubatch.seq_id[i][0], ubatch.pos != nullptr ? (int) ubatch.pos[i] : -1);
                    }
                    break;
                }
            }
        }
    }
    // S6: with rs_replay (MTP) a single-token ubatch without pending rows would be an in-place T = 1 step, the one run a wait_abort cannot roll back: FLE computes it (rare:
    // about one per request, the first token after the prompt; the next window takes the state over with that row pending)
    if (ours && g.replay && ubatch.n_tokens == 1) {
        bool in_place = g.own_pos >= 0;   // Basalt carries on from its own state: no pending rows
        if (!in_place) {                  // a hand-over: in place unless FLE left rows pending (then the run is a window of pending rows + this one)
            in_place = true;
            auto * hy1 = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
            llama_memory_recurrent * rc1 = hy1 != nullptr ? hy1->get_mem_recr() : nullptr;
            for (uint32_t i = 0; rc1 != nullptr && i < rc1->size; ++i) {
                if (rc1->cells[i].has_seq_id(0)) {
                    in_place = rc1->cells[i].rs_pend == 0;
                    break;
                }
            }
        }
        if (in_place) {
            ours = false;
            ++g.n_t1_fle;
        }
    }
    // S6: after a wait_abort FLE computes the next wait_pause ubatches (Basalt holds no state then: the fallback released it)
    if (ours && g.pause > 0) {
        --g.pause;
        ++g.n_paused;
        ours = false;
    }
    g.prompt = ours && (prompt || tail);
    g.prompt_tail = ours && tail;
    g.prompt_all = g.prompt && prompt_all;
    // without rs_replay (n_rs_seq = 0) FLE has no pending rows and no rollback: a window is committed whole by the next ubatch (teacher-forced evaluation, llama-kld-decode)
    if (!ours || g.broken) {
        if (g.own_pos >= 0) {
            release_ownership(g.broken ? "Basalt switched off" : "FLE computes this ubatch itself", ubatch.pos != nullptr ? (int64_t) ubatch.pos[0] : -1);
        }
        release_broken();   // no-op unless a failure switched Basalt off; after the write-back above Basalt owns nothing
        if (!ours) {
            ++g.n_released_other;
        }
        return false;
    }
    try {
        const double t0 = now_ms();
        if (!g.inited) {
            g.ctx_key = &lctx;
            if (!shadow_init(lctx)) {
                return false;
            }
            g.sched = lctx.sched.get();
            // the prompt chain is asked once whether it takes this model (dense weights Q8_0, experts resident); if not, FLE's own graph reads the prompts:
            // the 8-row windows it would fall back to are far slower than that
            if (prompt_s1b()) {
                const fle_basalt_api * pq = fle_basalt_get();
                fle_basalt_prompt_args q{};
                if (pq->prompt_run == nullptr || pq->prompt_run(g.bctx, &q) != FLE_BASALT_OK) {
                    g.prompt_chain_off = true;
                    std::fprintf(stderr, "fle-basalt replace: the prompt chain does not take this model (%s): FLE's own graph reads the prompts\n",
                                 pq->last_error != nullptr && pq->last_error() != nullptr ? pq->last_error() : "?");
                    if (g.prompt) {
                        g.prompt = false;
                        g.prompt_all = false;
                        ++g.n_released_other;
                        return false;
                    }
                }
            }
        }
        auto * hy = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
        if (hy == nullptr) {
            fail_once("the memory is not llama_memory_hybrid_idx");
            return false;
        }
        const int64_t pos = ubatch.pos[0];
        if (g.own_pos >= 0) {
            if (g.own_mem != hy) {
                release_ownership("another memory");
            } else {
                if (g.win_n > 0) {   // the open window: the rows before this ubatch's first position were accepted (the cut, if any, was announced by seq_rm)
                    const int keep = (int) (pos - g.own_pos);
                    if (g.win_cut >= 0 && g.win_cut != keep) {
                        std::fprintf(stderr, "fle-basalt replace: FATAL: seq_rm announced a cut after %d rows, the next ubatch starts after %d\n", g.win_cut, keep);
                        std::abort();
                    }
                    commit_window(keep, "next ubatch");
                }
                if (g.own_pos == pos) {
                    g.ms_pre_hook += now_ms() - t0;
                    return true;   // Basalt carries on
                }
                // the sequence moved without a memory event: the write-back would give FLE a state that is not the one of its cells
                std::fprintf(stderr, "fle-basalt replace: FATAL: Basalt holds the state of %lld tokens, the next token is at position %lld (a sequence change that was not announced)\n",
                             (long long) g.own_pos, (long long) pos);
                std::abort();
            }
        }
        ggml_backend_sched_synchronize(lctx.sched.get());   // FLE's previous step is done, the cells are final
        fle_basalt_cells cells{};
        int rs_cell = -1;
        std::string why;
        const int rb = build_cells(hy, pos, true, cells, rs_cell, why);
        if (rb == 1) {
            skip(why.c_str());
            return false;
        }
        if (rb != 0) {
            fail_once(why);
            return false;
        }
        // rs_replay: cache_s is the state before the rows FLE left pending; their tokens and PLE rows are those of the previous ubatch
        int n_pre = g.replay ? g.last_rs_pend : 0;
        if (n_pre > 0) {
            const auto & pv = g.prev;
            // FLE 2.1 W8b: the pending rows are the first n_pre rows of the previous ubatch (the accepted rows of FLE's last window)
            if ((int) pv.tok.size() < n_pre || pv.pos0 + n_pre != pos || pv.ple.size() != pv.tok.size() * (size_t) lctx.model.hparams.ple_n_heads) {
                skip("pending rows of FLE are not the previous ubatch (tokens / positions / PLE rows unavailable)");
                ++g.n_win_skip;
                return false;
            }
            if ((!g.prompt || g.prompt_tail) && n_pre > 8) {   // FLE 2.1 W8b: more than 8 rows in all run as two windows (replace_run)
                skip("more than 8 pending rows");
                return false;
            }
            cells.pos = (int32_t) (pos - n_pre);   // the state of the cells is the one before the pending rows; K/V and indexer of those rows are recomputed too
        }
        const fle_basalt_api * api = fle_basalt_get();
        const int r = api->shadow_handover(g.bctx, &cells);
        if (r != FLE_BASALT_OK) {
            fail_once(std::string("hand-over failed (") + std::to_string(r) + "): " + (api->last_error ? api->last_error() : "?"));
            return false;
        }
        g.own_pos = pos - n_pre;
        g.n_pre = n_pre;
        g.win_n = 0;
        g.win_cut = -1;
        g.own_mem = hy;
        ++g.n_handover;
        if (n_pre > 0) {
            ++g.n_handover_pend;
        }
        if (g.n_handover == 1 && std::getenv("FLE_BASALT_ROUNDTRIP") != nullptr) {
            // test of the write-back plumbing: FLE's recurrent row -> arena (done) -> FLE's row again; the row must not change by a single bit
            std::vector<float> before, after;
            read_state(hy, rs_cell, before);
            const int rw = api->replace_writeback(g.bctx, &cells);
            read_state(hy, rs_cell, after);
            const bool same = rw == FLE_BASALT_OK && before == after;
            std::fprintf(stderr, "fle-basalt replace: ROUNDTRIP hand-over -> write-back at position %lld: %zu floats, %s\n", (long long) pos, before.size(), same ? "bit-identical" : "DIFFERENT");
            const int rh = api->shadow_handover(g.bctx, &cells);
            if (rh != FLE_BASALT_OK) {
                std::fprintf(stderr, "fle-basalt replace: FATAL: second hand-over failed\n");
                std::abort();
            }
        }
        g.ms_hand += now_ms() - t0;
        if (g.n_handover <= 4) {
            std::fprintf(stderr, "fle-basalt replace: hand-over to Basalt at position %lld (%d pending rows recomputed), %.2f ms\n", (long long) pos, n_pre, now_ms() - t0);
        }
        return true;
    } catch (const std::exception & e) {
        fail_once(std::string("exception in the hand-over: ") + e.what());
        return false;
    }
}

// one row: the embedding row of the token and the PLE row (the n-gram heads FLE gathered, scaled), both as F32 [2048]
// stage 1b: the library's wait for the PLE rows (fle_basalt_prompt_args::ple_ready); idempotent
void voraus_start();
int ple_ready_join(void * user) {
    auto * j = (decltype(g.ple_job) *) user;
    for (auto & t : j->th) {
        if (t.joinable()) {
            t.join();
        }
    }
    j->th.clear();
    voraus_start();   // the row threads are free again: the next ubatch's rows (once per ubatch)
    return j->ok ? 0 : 1;
}

// Is the n-gram table (PLE) of this prompt ubatch mostly not in the page cache? 64 of its rows are looked up with mincore (no read, some 10 us). FLE_PLE_PREFETCH: 0 = never announce
// rows, 1 = FLE announces them itself before the ubatch (qwen4exp.cpp), unset = the reading threads announce them when this returns true.
bool ple_rows_cold(const llama_model & model, const int32_t * idx, size_t n) {
#if defined(__linux__)
    static const bool unset = std::getenv("FLE_PLE_PREFETCH") == nullptr;
    const ggml_tensor * pt = model.per_layer_tok_embd;
    if (!unset || pt == nullptr || pt->data == nullptr || n == 0 || !model.can_prefetch.count(pt)) {
        return false;
    }
    const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    const size_t n_probe = std::min<size_t>(64, n);
    int miss = 0;
    for (size_t k = 0; k < n_probe; ++k) {
        const uintptr_t a = (uintptr_t) pt->data + (size_t) idx[k * n / n_probe] * pt->nb[1];
        unsigned char in = 1;
        if (mincore((void *) (a & ~(page - 1)), 1, &in) != 0) {
            return false;
        }
        miss += (in & 1) == 0;
    }
    return miss * 16 > (int) n_probe;   // more than 1 in 16
#else
    (void) model; (void) idx; (void) n;
    return false;
#endif
}

bool fill_row(const llama_model & model, int32_t tok, const int32_t * ple_idx, float * embd_out, float * ple_out) {
    const ggml_tensor * te = model.tok_embd;
    if (te == nullptr || te->data == nullptr || te->ne[0] != kEmbd) {
        fail_once("token_embd not readable on the host");
        return false;
    }
    const auto * tr = ggml_get_type_traits(te->type);
    if (tr == nullptr || tr->to_float == nullptr) {
        fail_once("token_embd type has no to_float");
        return false;
    }
    if (embd_out != nullptr) {   // (nullptr: only the PLE row, ple_out nullptr: only the embedding row)
        tr->to_float((const char *) te->data + (size_t) tok * te->nb[1], embd_out, kEmbd);
    }
    if (ple_out == nullptr) {
        return true;
    }
    const ggml_tensor * pt = model.per_layer_tok_embd;
    const int hd = (int) model.hparams.ple_head_dim, nh = (int) model.hparams.ple_n_heads;
    if (pt == nullptr || hd * nh != kEmbd || ple_idx == nullptr) {
        fail_once("PLE rows not available (head dim * heads != 2048 or no rows noted)");
        return false;
    }
    const auto * tp = ggml_get_type_traits(pt->type);
    if (tp == nullptr || tp->to_float == nullptr) {
        fail_once("per_layer_tok_embd type has no to_float");
        return false;
    }
    thread_local std::vector<uint8_t> row_tmp;   // prompt rows are filled by several threads (fill_rows_par)
    row_tmp.resize(pt->nb[1]);
    const float scale = model.per_layer_tok_embd_s ? model.per_layer_tok_embd_scale : 1.0f;
    for (int h = 0; h < nh; ++h) {
        const int64_t row = ple_idx[h];
        if (pt->data != nullptr) {
            std::memcpy(row_tmp.data(), (const char *) pt->data + (size_t) row * pt->nb[1], pt->nb[1]);
        } else {
            ggml_backend_tensor_get(pt, row_tmp.data(), (size_t) row * pt->nb[1], pt->nb[1]);
        }
        tp->to_float(row_tmp.data(), ple_out + (size_t) h * hd, hd);
    }
    if (scale != 1.0f) {
        for (int i = 0; i < kEmbd; ++i) {
            ple_out[i] *= scale;
        }
    }
    return true;
}

// FLE_BASALT_ROWS_BF16 (default 0): the prompt chain's embedding and PLE rows as BF16.  The chain rounds both to BF16 before it uses them, so the target computes the same bits;
// the draft layer, which reads the same embedding rows, gets one more rounding.  Half the page-locked memory, half the buffers on the device, half the bus time.
bool rows_bf16_on() {
    static const bool on = [] {
        const fle_basalt_api * api = env_is("FLE_BASALT_ROWS_BF16", "1") ? fle_basalt_get() : nullptr;
        const char * c = std::getenv("FLE_BASALT_PROMPT_CHECK");   // (its reference windows read FP32 rows)
        const bool v = api != nullptr && api->caps != nullptr && (api->caps() & FLE_BASALT_CAPS_BF16) != 0 && (c == nullptr || std::atoi(c) <= 0);
        if (v) {
            std::fprintf(stderr, "fle-basalt replace: prompt rows travel as BF16 (FLE_BASALT_ROWS_BF16)\n");
        }
        return v;
    }();
    return on;
}
size_t pin_row_bytes() {   // a row in the page-locked buffers
    return (size_t) kEmbd * (rows_bf16_on() ? 2 : 4);
}
// the chain's rounding (bf() of its kernels): to nearest, ties to even
void round_bf16(const float * x, void * out) {
    uint16_t * y = (uint16_t *) out;
    for (int i = 0; i < kEmbd; ++i) {
        uint32_t u;
        std::memcpy(&u, x + i, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        y[i] = (uint16_t) (u >> 16);
    }
}
// fill_row in the type of the prompt rows
bool fill_row_typ(const llama_model & model, int32_t tok, const int32_t * ple_idx, void * embd_out, void * ple_out, bool bf16) {
    if (!bf16) {
        return fill_row(model, tok, ple_idx, (float *) embd_out, (float *) ple_out);
    }
    const ggml_tensor * pt = model.per_layer_tok_embd;
    if (ple_out != nullptr && pt != nullptr && pt->type == GGML_TYPE_BF16 && pt->data != nullptr && ple_idx != nullptr &&
            (model.per_layer_tok_embd_s == nullptr || model.per_layer_tok_embd_scale == 1.0f)) {   // the table's rows as they are
        const int nh = (int) model.hparams.ple_n_heads;
        const size_t hb = (size_t) model.hparams.ple_head_dim * 2;
        if (hb * nh == (size_t) kEmbd * 2) {
            for (int h = 0; h < nh; ++h) {
                std::memcpy((char *) ple_out + (size_t) h * hb, (const char *) pt->data + (size_t) ple_idx[h] * pt->nb[1], hb);
            }
            ple_out = nullptr;
            if (embd_out == nullptr) {
                return true;
            }
        }
    }
    float e[kEmbd], p[kEmbd];
    if (!fill_row(model, tok, ple_idx, embd_out != nullptr ? e : nullptr, ple_out != nullptr ? p : nullptr)) {
        return false;
    }
    if (embd_out != nullptr) {
        round_bf16(e, embd_out);
    }
    if (ple_out != nullptr) {
        round_bf16(p, ple_out);
    }
    return true;
}

// the most rows a prompt ubatch of this context brings, with the rows FLE left pending (<= 8)
int prompt_rows_max(const llama_context & lctx) {
    return (int) (lctx.fle_pub_big > 0 ? lctx.fle_pub_big : lctx.cparams.n_ubatch) + 8;
}

// page-locked memory for the embedding and PLE rows of `rows` prompt rows; nullptr: none to be had
ggml_backend_buffer_t prompt_pin_alloc(const llama_model & model, size_t rows) {
    ggml_backend_dev_t dev = model.dev_output();
    ggml_backend_buffer_type_t hbt = dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    ggml_backend_buffer_t b = hbt != nullptr ? ggml_backend_buft_alloc_buffer(hbt, 2 * rows * pin_row_bytes()) : nullptr;
    if (b != nullptr && ggml_backend_buffer_get_type(b) != hbt) {   // the CUDA backend hands out plain CPU memory when the page lock fails
        ggml_backend_buffer_free(b);
        b = nullptr;
    }
    return b;
}

bool voraus_on() {
    static const bool on = !env_is("FLE_BASALT_PROMPT_VORAUS", "0") && !env_is("FLE_BASALT_PROMPT_PIN", "0");
    return on;
}

// the second buffer, as large as the first one
bool voraus_buf(const llama_model & model, size_t rows) {
    auto & v = g.vor;
    if (v.off || v.rows >= rows) {
        return !v.off;
    }
    if (v.th.joinable()) {
        v.th.join();
    }
    v.pos0 = -1;
    if (v.buf != nullptr) {
        ggml_backend_buffer_free(v.buf);
        v.rows = 0;
    }
    v.buf = prompt_pin_alloc(model, rows);
    if (v.buf == nullptr) {
        v.off = true;
        std::fprintf(stderr, "fle-basalt replace: no page-locked memory for a second set of prompt rows: they are filled between the ubatches (FLE_BASALT_PROMPT_VORAUS)\n");
        return false;
    }
    v.rows = rows;
    return true;
}

// starts the job for the rows from g.vor.start on (set by replace_run, once per prompt ubatch)
void voraus_start() {
    auto & v = g.vor;
    const int64_t p0 = v.start;
    v.start = -1;
    if (p0 < 0 || v.model == nullptr || g.pin_rows == 0) {
        return;
    }
    const int n = (int) std::min<int64_t>((int64_t) v.wunsch.size() - p0, v.rows_max);
    if (n < 256 || !voraus_buf(*v.model, std::max(g.pin_rows, (size_t) n))) {   // the last rows of a prompt take no time
        return;
    }
    if (v.th.joinable()) {
        v.th.join();
    }
    static const int nt_env = std::getenv("FLE_BASALT_ROWS_THREADS") != nullptr ? std::max(1, std::atoi(std::getenv("FLE_BASALT_ROWS_THREADS"))) : 8;
    const int nt = std::max(1, std::min((nt_env + 1) / 2, n / 256));   // half the threads: there is time, and the chain's own thread keeps its core
    v.tok.assign(v.wunsch.begin() + p0, v.wunsch.begin() + p0 + n);
    v.ok = false;
    v.pos0 = p0;
    v.n = n;
    v.id = ++g.row_ids;
    ++v.n_job;
    const size_t zb = pin_row_bytes();
    const bool bf16 = rows_bf16_on();
    char * embd = (char *) ggml_backend_buffer_get_base(v.buf);
    char * ple = embd + v.rows * zb;
    try {
        v.th = std::thread([&v, embd, ple, p0, n, nt, zb, bf16] {
            const llama_model & model = *v.model;
            const int nh = (int) model.hparams.ple_n_heads;
            v.idx.resize((size_t) n * nh);
            const int64_t vor = std::min<int64_t>(p0, LLAMA_MAX_PLE_NGRAM);   // tokens before the first row that reach into its n-grams
            fle_ple_rows_of(model.hparams, v.wunsch.data() + (p0 - vor), vor, n, v.idx.data());
            const bool cold = ple_rows_cold(model, v.idx.data(), v.idx.size());
            std::atomic<bool> gut{true};
            auto teil = [&](int w) {
                const int a = (int) ((int64_t) n * w / nt), b = (int) ((int64_t) n * (w + 1) / nt);
                if (cold) {   // as in replace_run: the disk works on the whole part at once
                    llama_prefetch_rows(model.per_layer_tok_embd, v.idx.data() + (size_t) a * nh, (size_t) (b - a) * nh);
                }
                for (int i = a; i < b && gut.load(std::memory_order_relaxed); ++i) {
                    if (!fill_row_typ(model, v.tok[(size_t) i], v.idx.data() + (size_t) i * nh, embd + (size_t) i * zb, ple + (size_t) i * zb, bf16)) {
                        gut = false;
                    }
                }
            };
            std::vector<std::thread> th;
            for (int w = 1; w < nt; ++w) {
                th.emplace_back(teil, w);
            }
            teil(0);
            for (auto & x : th) {
                x.join();
            }
            v.ok = gut.load();
        });
    } catch (const std::system_error &) {
        v.pos0 = -1;   // no thread: the rows are filled when they are needed
    }
}

// the rows of this ubatch were prepared: the two buffers change places, embd / ple = its rows.  Everything the rows depend on is compared, the PLE rows with the ones
// set_input gathered from FLE's own cells
bool voraus_take(const llama_ubatch & ubatch, int T, int nh, float *& embd, float *& ple) {
    auto & v = g.vor;
    if (v.pos0 < 0) {
        return false;
    }
    if (v.pos0 != ubatch.pos[0] || T > v.n || std::memcmp(v.tok.data(), ubatch.token, (size_t) T * sizeof(int32_t)) != 0) {
        ++v.n_miss;   // the thread is joined before the next job or the end
        return false;
    }
    const double t0 = now_ms();
    if (v.th.joinable()) {
        v.th.join();
    }
    v.ms_wait += now_ms() - t0;
    v.pos0 = -1;
    if (!v.ok || std::memcmp(v.idx.data(), g.ple_idx.data(), (size_t) T * nh * sizeof(int32_t)) != 0) {
        ++v.n_miss;
        return false;
    }
    std::swap(g.pin_buf, v.buf);
    std::swap(g.pin_rows, v.rows);
    g.pin_id = v.id;
    embd = (float *) ggml_backend_buffer_get_base(g.pin_buf);
    ple = (float *) ((char *) embd + g.pin_rows * pin_row_bytes());
    ++v.n_take;
    return true;
}

// FLE_BASALT_PROMPT_NEXT: the library has launched the whole chain of an ubatch and asks for the embedding rows of the next one, to send them beside it
bool next_on() {
    static const bool on = !env_is("FLE_BASALT_PROMPT_NEXT", "0") && (fle_basalt_get()->caps == nullptr ? 0 : fle_basalt_get()->caps() & FLE_BASALT_CAPS_NEXT) != 0;
    return on;
}
const void * naechste_zeilen(void * /*user*/, int32_t * n, uint64_t * id) {
    auto & v = g.vor;
    if (v.pos0 < 0 || v.buf == nullptr) {
        return nullptr;
    }
    if (v.th.joinable()) {   // (the chain has several hundred ms to go)
        v.th.join();
    }
    if (!v.ok) {
        return nullptr;
    }
    *n = v.n;
    *id = v.id_up = v.id;
    return ggml_backend_buffer_get_base(v.buf);
}

// the library's question for the PLE rows of an ubatch whose rows were prepared: they are complete, but their upload would share the bus with the embedding rows the first
// layer is waiting for.  So the answer comes when those are over (user: the time in ms); the device has the first layer to compute meanwhile
int ple_ready_nach(void * user) {
    const double t_frei = *(const double *) user;
    while (now_ms() < t_frei) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return 0;
}

// FLE_BASALT_PROMPT_PIN (default on, 0 = std::vector as before): the prompt chain's rows in page-locked memory, so its uploads need no staging copy.
// Only for fle_basalt_prompt_run, which is done with the rows when it returns.  false: use the vectors
bool prompt_pin(const llama_context & lctx, int n_rows, float *& embd, float *& ple) {
    static const bool on = !env_is("FLE_BASALT_PROMPT_PIN", "0");
    if (!on || g.pin_off) {
        return false;
    }
    if (g.pin_rows < (size_t) n_rows) {
        if (g.pin_buf != nullptr) {
            ggml_backend_buffer_free(g.pin_buf);
            g.pin_buf = nullptr;
            g.pin_rows = 0;
        }
        const size_t rows = (size_t) std::max(n_rows, prompt_rows_max(lctx));
        const size_t bytes = 2 * rows * pin_row_bytes();
        ggml_backend_buffer_t b = prompt_pin_alloc(lctx.model, rows);
        if (b == nullptr) {
            g.pin_off = true;
            std::fprintf(stderr, "fle-basalt replace: no page-locked memory for the prompt rows (%.1f MiB): pageable rows\n", bytes / 1048576.0);
            return false;
        }
        g.pin_buf = b;
        g.pin_rows = rows;
        std::fprintf(stderr, "fle-basalt replace: prompt rows page-locked, %.1f MiB for %zu rows (FLE_BASALT_PROMPT_PIN)\n", bytes / 1048576.0, rows);
        if (g.vor.an && voraus_on() && voraus_buf(lctx.model, rows)) {   // now, with the first ubatch (the server's warm-up), and not in the middle of a prompt
            std::fprintf(stderr, "fle-basalt replace: a second set for the rows of the next ubatch, filled while the chain runs (FLE_BASALT_PROMPT_VORAUS)\n");
        }
    }
    embd = (float *) ggml_backend_buffer_get_base(g.pin_buf);
    ple = (float *) ((char *) embd + g.pin_rows * pin_row_bytes());
    g.pin_id = ++g.row_ids;   // the caller fills them now
    return true;
}

// FLE's embedding row and PLE row of the token (host), as the S2a shadow computes them (T = 1: the rows noted by set_input)
bool compute_rows(const llama_model & model, int32_t tok) {
    const int nh = (int) model.hparams.ple_n_heads;
    if ((int) g.ple_idx.size() != nh) {
        fail_once("PLE rows not available (head dim * heads != 2048 or no rows noted)");
        return false;
    }
    return fill_row(model, tok, g.ple_idx.data(), g.embd_row.data(), g.ple_row.data());
}

} // namespace

bool fle_basalt_shadow_pre(llama_context & lctx, const llama_ubatch & ubatch) {
    g.kand_n = 0;   // V2f: lists belong to the ubatch that produced them
    if (g.rows_ctx == (const void *) &lctx) {
        g.rows_dst = nullptr;   // and so do rows nobody asked for
    }
    if (mode() == 2) {
        const bool ours = replace_pre(lctx, ubatch);
        if (!ours) {
            fle_basalt_state_wait();   // FLE_CKPT_ASYNC: FLE's own graph writes the recurrent row
        }
        return ours;
    }
    if (mode() != 1 || g.broken) {
        return false;
    }
    g.pending = false;
    if (ubatch.n_tokens != 1 || ubatch.n_seqs != 1 || ubatch.token == nullptr || ubatch.pos == nullptr || ubatch.pos[0] <= 0) {
        skip("not a single decode token (prefill chunk, image, first token)");   // prefill chunks, images, the very first token: no shadow step (the next one hands everything over again)
        return false;
    }
    try {
        const double t0 = now_ms();
        if (!g.inited) {
            g.ctx_key = &lctx;
            if (!shadow_init(lctx)) {
                return false;
            }
        } else if (g.ctx_key != &lctx) {
            return false;   // a second context (e.g. a draft model): not shadowed
        }
        const fle_basalt_api * api = fle_basalt_get();
        auto * hy = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
        if (hy == nullptr) {
            fail_once("the memory is not llama_memory_hybrid_idx");
            return false;
        }
        ggml_backend_sched_synchronize(lctx.sched.get());   // FLE's previous step is done, the cells are final
        const int64_t pos = ubatch.pos[0];
        fle_basalt_cells cells{};
        int rs_cell = -1;
        std::string why;
        const int rb = build_cells(hy, pos, true, cells, rs_cell, why);
        if (rb == 1) {
            skip(why.c_str());
            return false;
        }
        if (rb != 0) {
            fail_once(why);
            return false;
        }
        const int r = api->shadow_handover(g.bctx, &cells);
        if (r != FLE_BASALT_OK) {
            fail_once(std::string("hand-over failed (") + std::to_string(r) + "): " + (api->last_error ? api->last_error() : "?"));
            return false;
        }
        g.pending = true;
        g.pending_pos = pos;
        g.ms_pre += now_ms() - t0;
    } catch (const std::exception & e) {
        fail_once(std::string("exception in the hand-over: ") + e.what());
    }
    return false;
}

// S2b / S4: the step (T = 1) or the window (T = 2..4, plus the rows FLE left pending) instead of graph_compute (the graph is built, its inputs are set, the memory is applied)
// ---------------------------------------------------------------------------------------------------------------- FLE_BASALT_FRUEH
// The host off the way between two decode windows (bits, default 0):
//   1  the next window is launched as soon as the draft chain has ended.  Its rows are filled while the chain runs, one per draft.  The server's own batch, graph and inputs follow while
//      the card computes; replace_run_basalt then finds the window under way.  The library compares every row bit for bit and computes the window again where FLE wants another one.
//   2  (needs 1) the draft layer's catch-up and the layer of its next first row are launched behind that window, with the acceptance and the next token drawn on the card.  FLE's own
//      acceptance follows as before and alone decides; the rows are taken over when it names the same position and token.
// One sequence only (common/speculative.cpp asks for it with --parallel 1).
extern "C" LLAMA_API bool llama_fle_ple_kalt(void);

namespace {
struct frueh_state {
    bool da = false;                        // req belongs to the chain that runs next
    fle_frueh_req req{};
    int32_t n_cand = 0, kopf = 0;           // how FLE asked for its last window
    std::vector<float> embd, ple, embd_dft; // [8][2048] each
    std::vector<int32_t> idx;               // [8][heads] n-gram rows
    int32_t text[16 + 8] = {};              // the tokens before the window, then its rows
    int     n_zeilen = 0;                   // rows of the window that are filled
    int     n_angesagt = 0;                 // rows announced to the kernel (the n-gram table is not in RAM), row 0 by common/speculative.cpp
    fle_basalt_vorgriff_t vorgriff = nullptr;
    bool    gesucht = false;
    double  ms_zeilen = 0;                  // host time of this window's rows
    uint64_t n_fehler = 0;
} fr;

int frueh_bits() {
    static const int n = [] {
        const char * e = std::getenv("FLE_BASALT_FRUEH");
        int b = e != nullptr ? std::atoi(e) : 0;
        if ((b & 1) == 0) {
            b = 0;
        }
        if (b != 0) {
            std::fprintf(stderr, "fle-basalt: FLE_BASALT_FRUEH=%d: the next window is launched at the end of the draft chain%s\n", b,
                         (b & 2) != 0 ? ", the draft layer's next row behind it" : "");
        }
        return b;
    }();
    return n;
}

// rows 0 .. n - 1 of the next window (row 0 = the sampled token, then the drafts in fr.text) as replace_run_basalt fills them
bool frueh_zeilen(int n) {
    const llama_model & model = *g.model_key;
    const int nh = (int) model.hparams.ple_n_heads;
    const double t0 = now_ms();
    for (; fr.n_zeilen < n; ++fr.n_zeilen) {
        const int i = fr.n_zeilen;
        int32_t * idx = fr.idx.data() + (size_t) i * nh;
        fle_ple_rows_of(model.hparams, fr.text, fr.req.n_vor + i, 1, idx);
        if (!fill_row(model, fr.text[fr.req.n_vor + i], idx, fr.embd.data() + (size_t) i * kEmbd, fr.ple.data() + (size_t) i * kEmbd)) {
            return false;
        }
    }
    fr.ms_zeilen += now_ms() - t0;
    return true;
}

// rows von .. bis - 1 of the next window announced to the kernel, all heads at once (fr.text holds their tokens); nothing while the table is in RAM
void frueh_ansagen(int von, int bis) {
    const llama_model & model = *g.model_key;
    if (von >= bis || !llama_fle_ple_kalt() || model.per_layer_tok_embd == nullptr || !model.can_prefetch.count(model.per_layer_tok_embd)) {
        return;
    }
    const int nh = (int) model.hparams.ple_n_heads;
    int32_t * idx = fr.idx.data() + (size_t) von * nh;   // (frueh_zeilen computes them again when it reads)
    fle_ple_rows_of(model.hparams, fr.text, fr.req.n_vor + von, bis - von, idx);
    llama_prefetch_rows(model.per_layer_tok_embd, idx, (size_t) (bis - von) * nh);
}
}  // namespace

void fle_basalt_frueh(const llama_context * ctx_tgt, const fle_frueh_req * req);   // called from llama-context.cpp
void fle_basalt_frueh(const llama_context * ctx_tgt, const fle_frueh_req * req) {   // after chain_request: this draft's chain ends with the launch of the next window
    fr.da = false;
    if (req == nullptr || frueh_bits() == 0 || mode() != 2 || !g.inited || g.broken || g.ctx_key != ctx_tgt || g.model_key == nullptr || g.mc != nullptr || g.pause > 0 ||
        g.own_pos != req->pos0 || g.win_n != 0 || g.n_pre != 0 || fr.n_cand <= 0 || fr.kopf != 1 || req->plan == nullptr || req->n_vor < 0 || req->n_vor > 16) {
        return;
    }
    const fle_basalt_api * api = fle_basalt_get();
    if (api == nullptr || api->caps == nullptr || (api->caps() & FLE_BASALT_CAPS_FRUEH) == 0) {
        return;
    }
    if (fr.embd.empty()) {
        fr.embd.resize((size_t) 8 * kEmbd);
        fr.ple.resize((size_t) 8 * kEmbd);
        fr.embd_dft.resize((size_t) 8 * kEmbd);
        fr.idx.resize((size_t) 8 * g.model_key->hparams.ple_n_heads);
    }
    fr.req = *req;
    std::copy(req->vor, req->vor + req->n_vor, fr.text);
    fr.text[req->n_vor] = req->id_last;
    fr.n_zeilen = 0;
    fr.n_angesagt = 1;
    fr.ms_zeilen = 0;
    fr.da = true;
}

static bool replace_run_basalt(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res) {
    if (g.inited && &lctx != g.ctx_key) {
        return fle_basalt_mtp_on() && mtp_run(lctx, ubatch, res);   // V2c: the draft context
    }
    if (mode() != 2 || g.own_pos < 0) {
        return false;
    }
    try {
        const double t0 = now_ms();
        const fle_basalt_api * api = fle_basalt_get();
        const int T = (int) ubatch.n_tokens;
        const int64_t pos = ubatch.pos[0];            // first position of this ubatch
        const int64_t last = pos + T - 1;
        const int n_pre = g.n_pre;                    // rows FLE left pending in front of it (rs_replay)
        auto * hy = g.own_mem;
        // cheap checks of the cells the double write relies on (cell index = position for the new rows, nothing else in the cache): O(1)
        bool ok = g.own_pos + n_pre == pos && g.win_n == 0;
        if (ok) {
            llama_kv_cache * kv = hy->get_mem_attn();
            llama_kv_cache * ki = hy->get_mem_idx();
            llama_memory_recurrent * rc = hy->get_mem_recr();
            const llama_kv_cells & ck = kv->v_cells[0];
            const llama_kv_cells & ci = ki->v_cells[0];
            ok = !ck.is_empty((uint32_t) last) && ck.pos_get((uint32_t) last) == last && ck.get_used() == (uint32_t) last + 1 &&
                 !ci.is_empty((uint32_t) last) && ci.pos_get((uint32_t) last) == last && ci.get_used() == (uint32_t) last + 1;
            if (ok) {
                int rs_cell = -1;
                for (uint32_t i = 0; i < rc->size; ++i) {
                    if (rc->cells[i].has_seq_id(0)) {
                        rs_cell = (int) i;
                        break;
                    }
                }
                ok = rs_cell >= 0 && rc->cells[rs_cell].pos == last && (g.replay || rc->cells[rs_cell].rs_pend == 0);
            }
        }
        ggml_tensor * tl = res != nullptr ? res->get_logits() : nullptr;
        // Prefill S0: a prompt ubatch has at most one output row (its last)
        const int n_out_ub = g.prompt ? (g.prompt_all ? T : (ubatch.output != nullptr && ubatch.output[T - 1] != 0 ? 1 : 0)) : T;
        const bool logits_ok = n_out_ub == 0 || (tl != nullptr && tl->ne[0] == kVocab && tl->type == GGML_TYPE_F32 && tl->ne[1] == n_out_ub && tl->data != nullptr &&
                                                 !ggml_backend_buffer_is_host(tl->buffer));
        const int nh = (int) lctx.model.hparams.ple_n_heads;
        const bool rows_ok = (int) g.ple_idx.size() == T * nh && (n_pre == 0 || ((int) g.prev.tok.size() >= n_pre && g.prev.ple.size() == g.prev.tok.size() * (size_t) nh));
        if (!ok || !logits_ok || !rows_ok) {
            ++g.n_fallback;
            const bool sound = n_pre > 0 || !g.replay;   // S6: see the wait_abort case below
            std::fprintf(stderr, "fle-basalt replace: the %s failed at position %lld (T = %d, %d pending rows), %s\n", !ok ? "cell check" : (!logits_ok ? "logits tensor check" : "row check"),
                         (long long) pos, T, n_pre, sound ? "FLE computes this step itself" : "FATAL: with rs_replay FLE's graph of this ubatch expects rows Basalt holds");
            if (n_pre > 0) {
                // S6: nothing ran since the hand-over, FLE's recurrent row (with its pending rows) is untouched: drop the ownership without a write-back
                g.n_pre = 0;
                g.own_pos = -1;
                g.own_mem = nullptr;
                return false;
            }
            if (!sound) {
                std::abort();
            }
            release_ownership("check failed", pos);
            return false;
        }
        ggml_backend_sched_synchronize(lctx.sched.get());   // FLE's input uploads and the previous logits read are done
        const double t_sync_end = now_ms();
        g.ms_sync += t_sync_end - t0;
        const int n_rows = n_pre + T;
        // experts in host memory: the prompt chain streams every expert of every host layer whatever the number of rows, the 8-row windows only those the rows select:
        // prompt ubatches below FLE_BASALT_PROMPT_MIN rows (default 8 + 3 per host layer, 0 = always the chain) take the windows
        static const int prompt_min = std::getenv("FLE_BASALT_PROMPT_MIN") != nullptr ? std::max(0, std::atoi(std::getenv("FLE_BASALT_PROMPT_MIN"))) : 8 + 3 * g.mc_layers;   // 128 at 40 host layers: the chain's fixed cost is their bus time
        const bool prompt_small = g.prompt_tail || (g.prompt && prompt_s1b() && !g.prompt_all && g.mc != nullptr && n_pre < 8 && n_rows < prompt_min);
        if (prompt_small && !g.prompt_tail) {
            static bool told = false;
            if (!told) {
                told = true;
                std::fprintf(stderr, "fle-basalt replace: prompt ubatches below %d rows run as 8-row windows (experts in host memory; FLE_BASALT_PROMPT_MIN)\n", prompt_min);
            }
        }
        const bool chain = g.prompt && prompt_s1b() && !g.prompt_chain_off && api->prompt_run != nullptr;
        float * embd_p = nullptr;   // [n_rows][2048]: page-locked for the prompt chain, else the vectors
        float * ple_p = nullptr;
        const bool bereit = chain && !prompt_small && n_pre == 0 && voraus_take(ubatch, T, nh, embd_p, ple_p);   // FLE_BASALT_PROMPT_VORAUS: both kinds of rows are there
        const bool pinned = bereit || (chain && !(rows_bf16_on() && prompt_small) && prompt_pin(lctx, n_rows, embd_p, ple_p));   // (the windows of a small ubatch read FP32 rows)
        const bool bf16 = pinned && rows_bf16_on();
        const size_t zb = (size_t) kEmbd * (bf16 ? 2 : 4);   // bytes of a row
        if (!pinned) {
            if (g.embd_rows.size() < (size_t) n_rows * kEmbd) {
                g.embd_rows.resize((size_t) n_rows * kEmbd);
                g.ple_rows.resize((size_t) n_rows * kEmbd);
            }
            embd_p = g.embd_rows.data();
            ple_p = g.ple_rows.data();
        }
        for (int j = 0; j < n_pre; ++j) {
            if (!fill_row_typ(lctx.model, g.prev.tok[(size_t) j], g.prev.ple.data() + (size_t) j * nh, (char *) embd_p + (size_t) j * zb, (char *) ple_p + (size_t) j * zb, bf16)) {
                std::fprintf(stderr, "fle-basalt replace: FATAL: rows of the pending tokens not available\n");
                std::abort();
            }
        }
        // prompt ubatches: the rows on several threads (FLE_BASALT_ROWS_THREADS, default 8; 1 = one thread as before): the PLE rows are random reads of the mapped table
        static const int rows_threads = std::getenv("FLE_BASALT_ROWS_THREADS") != nullptr ? std::max(1, std::atoi(std::getenv("FLE_BASALT_ROWS_THREADS"))) : 8;
        const int nthr = T >= 256 ? std::min(rows_threads, T / 128) : 1;
        std::atomic<bool> fill_ok{true};
        // stage 1b: the PLE rows (random reads of the mapped table) on threads that run on while the chain computes layer 0 (the library waits for them through
        // ple_ready before layer 1); here only the embedding rows.  FLE_BASALT_PLE_OVERLAP=0: both here.
        static const bool ple_overlap = !env_is("FLE_BASALT_PLE_OVERLAP", "0");
        const bool ple_later = chain && ple_overlap && T >= 256 && !prompt_small && !bereit;
        auto fill_part = [&](int a, int b) {
            for (int i = a; i < b && fill_ok.load(std::memory_order_relaxed); ++i) {
                if (!fill_row_typ(lctx.model, ubatch.token[i], g.ple_idx.data() + (size_t) i * nh, (char *) embd_p + (size_t) (n_pre + i) * zb,
                                  ple_later ? nullptr : (char *) ple_p + (size_t) (n_pre + i) * zb, bf16)) {
                    fill_ok = false;
                }
            }
        };
        if (bereit) {
            // nothing to fill
        } else if (nthr <= 1) {
            fill_part(0, T);
        } else {
            std::vector<std::thread> th;
            for (int w = 1; w < nthr; ++w) {
                th.emplace_back(fill_part, (int) ((int64_t) T * w / nthr), (int) ((int64_t) T * (w + 1) / nthr));
            }
            fill_part(0, T / nthr);
            for (auto & x : th) {
                x.join();
            }
        }
        if (!fill_ok) {
            release_ownership("rows not available", pos);
            return false;
        }
        if (ple_later) {   // the PLE rows' threads (joined by ple_ready_join: the library's wait, and always after the call)
            g.ple_job.ok = true;
            const int nt = std::max(1, std::min(rows_threads, T / 128));
            const bool cold = ple_rows_cold(lctx.model, g.ple_idx.data(), (size_t) T * nh);
            for (int w = 0; w < nt; ++w) {
                const int a = (int) ((int64_t) T * w / nt), b = (int) ((int64_t) T * (w + 1) / nt);
                g.ple_job.th.emplace_back([&lctx, &ubatch, nh, n_pre, a, b, cold, ple_p, zb, bf16] {
                    if (cold) {   // announce the whole part first: the disk then works on hundreds of rows at once instead of one per thread
                        llama_prefetch_rows(lctx.model.per_layer_tok_embd, g.ple_idx.data() + (size_t) a * nh, (size_t) (b - a) * nh);
                    }
                    for (int i = a; i < b; ++i) {
                        if (!fill_row_typ(lctx.model, ubatch.token[i], g.ple_idx.data() + (size_t) i * nh, nullptr, (char *) ple_p + (size_t) (n_pre + i) * zb, bf16)) {
                            g.ple_job.ok = false;
                        }
                    }
                });
            }
        }
        if (pinned) {
            g.pin_tok.assign(g.prev.tok.begin(), g.prev.tok.begin() + n_pre);
            g.pin_tok.insert(g.pin_tok.end(), ubatch.token, ubatch.token + T);
            g.pin_pos0 = pos - n_pre;
        }
        if (g.prompt) {
            g.ms_prompt_rows += now_ms() - t_sync_end;
        }
        if (g.prompt) {
            // Prefill S0: committed windows of up to 8 rows (the first one with FLE's pending rows), h rows for every row, logits only for the last row when it is an output
            const bool pdev = lctx.cparams.embeddings_nextn_dev && lctx.h_nextn_dev != nullptr;
            const ggml_tensor * hd = pdev ? lctx.h_nextn_dev : nullptr;
            if (pdev && (hd->ne[0] != 8192 || hd->type != GGML_TYPE_F32 || hd->data == nullptr || ubatch.data == nullptr || (int) ubatch.data->batch_idxs.size() != T)) {
                std::fprintf(stderr, "fle-basalt replace: FATAL: the h_nextn device buffer is not F32 [8192, rows] or the batch rows are unknown (prompt)\n");
                std::abort();
            }
            ggml_tensor * pth = lctx.cparams.embeddings_nextn && !pdev && res != nullptr ? res->get_h_nextn() : nullptr;
            if (pth != nullptr && (pth->ne[0] != 8192 || pth->type != GGML_TYPE_F32 || pth->data == nullptr || pth->ne[1] < T)) {
                std::fprintf(stderr, "fle-basalt replace: FATAL: the h_nextn tensor of the graph is not F32 [8192, rows] (prompt)\n");
                std::abort();
            }
            const double t_lib0 = now_ms();
            g.ms_rows += t_lib0 - t_sync_end;
            if (prompt_s1b() && api->prompt_run != nullptr && !g.prompt_chain_off && !prompt_small) {
                // stage 1b: all rows (FLE's pending rows first) in one call; the arena advances by all of them
                std::vector<int32_t> hidx;
                fle_basalt_prompt_args pa{};
                pa.pos = (int32_t) g.own_pos;
                pa.n_rows = n_pre + T;
                pa.n_out0 = n_pre;
                pa.n_rows_max = (int32_t) prompt_rows_max(lctx);   // FLE_BASALT_PROMPT_UB or -ub, plus FLE's pending rows
                pa.host_pinned = pinned ? 1 : 0;
                pa.embd_type = bf16 ? 1 : 0;
                pa.embd_id = pinned ? g.pin_id : 0;
                pa.n_vocab = kVocab;
                pa.embd = embd_p;
                pa.ple_embd = ple_p;
                pa.logits_dev = n_out_ub >= 1 ? (float *) tl->data : nullptr;
                if (!g.ple_job.th.empty()) {
                    pa.ple_ready = ple_ready_join;
                    pa.ple_user = &g.ple_job;
                }
                pa.logits_all = g.prompt_all ? 1 : 0;
                if (hd != nullptr) {
                    hidx.resize((size_t) T);
                    for (int i = 0; i < T; ++i) {
                        hidx[(size_t) i] = (int32_t) ubatch.data->batch_idxs[(size_t) i];
                    }
                    pa.h_dev[0] = (float *) hd->data;
                    pa.h_ld[0] = (int64_t) hd->nb[1];
                    pa.h_idx[0] = hidx.data();
                }
                if (pth != nullptr) {
                    pa.h_dev[1] = (float *) pth->data;
                    pa.h_ld[1] = (int64_t) pth->nb[1];
                }
                // FLE_BASALT_PROMPT_VORAUS: the rows behind this ubatch, now or (PLE threads still at work) from ple_ready_join
                if (voraus_on() && g.vor.an && pinned && pos + T < (int64_t) g.vor.wunsch.size() &&
                    std::memcmp(g.vor.wunsch.data() + pos, ubatch.token, (size_t) T * sizeof(int32_t)) == 0) {
                    g.vor.model = &lctx.model;
                    g.vor.rows_max = prompt_rows_max(lctx) - 8;
                    g.vor.start = pos + T;
                    if (g.ple_job.th.empty()) {
                        voraus_start();
                    }
                    // (with a borrowed ring the library fetches ahead only when a next call is announced: a rest too short for the chain is none)
                    static const bool leihe = std::getenv("FLE_BASALT_PROMPT_LEIHE") != nullptr && (std::atoi(std::getenv("FLE_BASALT_PROMPT_LEIHE")) & 1) != 0;
                    if (next_on() && !(leihe && g.mc != nullptr && (int64_t) g.vor.wunsch.size() - (pos + T) < prompt_min)) {
                        pa.next_embd = naechste_zeilen;
                    }
                }
                static const bool ple_nach = !env_is("FLE_BASALT_PROMPT_VORAUS", "2");   // 2: both uploads at once
                double t_frei = 0;
                if (bereit && ple_nach && T >= 256) {
                    t_frei = g.vor.id_up == g.pin_id ? 0 : now_ms() + (double) T * (double) zb / 17.0e6;   // the embedding rows at 20 GB/s (measured 18 to 29) and the call's start
                    pa.ple_ready = ple_ready_nach;
                    pa.ple_user = &t_frei;
                }
                marken_vor(hy, g.own_pos, pa);
                mc_before_window();
                const int pr = api->prompt_run(g.bctx, &pa);
                mc_after_window();
                ple_ready_join(&g.ple_job);   // the rows' threads are done whatever the call did (the S0 windows below read the rows)
                if (pr == FLE_BASALT_E_NOT_IMPL && g.prompt_all) {
                    std::fprintf(stderr, "fle-basalt replace: FATAL: the prompt chain does not take this model and the ubatch wants the logits of all rows (%s)\n",
                                 api->last_error ? api->last_error() : "?");
                    std::abort();
                } else if (pr == FLE_BASALT_E_NOT_IMPL) {
                    g.prompt_chain_off = true;   // the library said why on stderr; the S0 windows below take this and every later prompt ubatch
                    if (bf16) {                  // ... and they read FP32 rows
                        g.embd_rows.resize((size_t) n_rows * kEmbd);
                        g.ple_rows.resize((size_t) n_rows * kEmbd);
                        embd_p = g.embd_rows.data();
                        ple_p = g.ple_rows.data();
                        for (int j = 0; j < n_rows; ++j) {
                            const int i = j - n_pre;
                            if (!fill_row(lctx.model, i < 0 ? g.prev.tok[(size_t) j] : ubatch.token[i], i < 0 ? g.prev.ple.data() + (size_t) j * nh : g.ple_idx.data() + (size_t) i * nh,
                                          embd_p + (size_t) j * kEmbd, ple_p + (size_t) j * kEmbd)) {
                                std::fprintf(stderr, "fle-basalt replace: FATAL: the prompt rows are not available\n");
                                std::abort();
                            }
                        }
                    }
                } else if (pr != FLE_BASALT_OK) {
                    std::fprintf(stderr, "fle-basalt replace: FATAL: prompt chain failed at position %d (%d rows, %d): %s\n", pa.pos, pa.n_rows, pr,
                                 api->last_error ? api->last_error() : "?");
                    std::abort();
                } else {
                    marken_nach(pa);
                    g.own_pos += pa.n_rows;
                    g.prompt_chain_ok = true;
                    if (!g.prompt_big_seen && lctx.fle_pub_big > 0 && ubatch.n_tokens > lctx.cparams.n_ubatch) {
                        g.prompt_big_seen = true;
                        std::fprintf(stderr, "fle-basalt replace: first large prompt ubatch: %d rows, FLE's graph is reserved for %u (FLE_BASALT_PROMPT_UB)\n", T,
                                     lctx.cparams.n_ubatch);
                    }
                    g.n_pre = 0;
                    g.ms_lib += now_ms() - t_lib0;
                    ++g.n_prompt;
                    ++g.n_prompt_win;
                    g.n_prompt_rows += (uint64_t) T;
                    g.ms_prompt += now_ms() - t0;
                    if (g.n_prompt <= 4) {
                        std::fprintf(stderr, "fle-basalt replace: prompt ubatch at position %lld, %d rows (+%d pending), %.1f ms (stage 1b chain, library %.1f ms)\n", (long long) pos,
                                     T, n_pre, now_ms() - t0, pa.ms_step);
                    }
                    return true;
                }
            }
            int done = 0, weg = 0;   // rows of the ubatch and pending rows that are through
            while (done < T) {
                const int pre = std::min(n_pre - weg, 8);
                int take = std::min(8 - pre, T - done);   // 0: 8 pending rows are a window of their own
                if (prompt_small && take > 1 && T - done - take == 1) {
                    --take;   // no single row at the end: a one-row step is in place, the one run a wait_abort cannot roll back
                }
                const int nr = pre + take;
                const bool last_w = done + take == T;
                fle_basalt_window_step_args pa{};
                pa.pos = (int32_t) g.own_pos;
                pa.n_rows = nr;
                pa.n_out0 = take > 0 ? pre : pre - 1;   // (the library wants an output row; nobody reads this one)
                pa.n_vocab = kVocab;
                pa.embd = embd_p + (size_t) (weg + done) * kEmbd;
                pa.ple_embd = ple_p + (size_t) (weg + done) * kEmbd;
                if (last_w && n_out_ub == 1) {
                    pa.logits_dev = (float *) tl->data;
                    pa.n_logits = 1;
                } else {
                    pa.logits_dev = nullptr;
                    pa.n_logits = -1;
                }
                for (int j = 0; j < take; ++j) {
                    const int i = done + j;
                    if (hd != nullptr) {
                        pa.h_rows[0][j] = (float *) ((char *) hd->data + (size_t) ubatch.data->batch_idxs[(size_t) i] * hd->nb[1]);
                    }
                    if (pth != nullptr) {
                        pa.h_rows[1][j] = (float *) ((char *) pth->data + (size_t) i * pth->nb[1]);
                    }
                }
                mc_before_window();
                const int pr = api->window_run(g.bctx, &pa);
                mc_after_window();
                if (pr != FLE_BASALT_OK) {
                    std::fprintf(stderr, "fle-basalt replace: FATAL: prompt window failed at position %d (%d rows, %d): %s\n", pa.pos, nr, pr, api->last_error ? api->last_error() : "?");
                    std::abort();
                }
                if (pa.plan_err != 0) {
                    std::fprintf(stderr, "fle-basalt replace: %s: expert plan error word %d in a prompt window at position %d\n", g.mc != nullptr ? "FATAL (moe-cache)" : "warning",
                                 pa.plan_err, pa.pos);
                    if (g.mc != nullptr) {
                        std::abort();
                    }
                }
                if (nr == 1) {
                    g.own_pos += 1;   // one row is the in-place step: the library advanced the state, no window is open
                } else {
                    g.win_n = nr;
                    commit_window(nr, "prompt window");   // own_pos += nr
                }
                ++g.n_prompt_win;
                weg += pre;
                done += take;
            }
            g.n_pre = 0;
            g.ms_lib += now_ms() - t_lib0;
            ++g.n_prompt;
            g.n_prompt_rows += (uint64_t) T;
            g.ms_prompt += now_ms() - t0;
            if (g.n_prompt <= 4) {
                std::fprintf(stderr, "fle-basalt replace: prompt ubatch at position %lld, %d rows (+%d pending), %.1f ms (S0 windows)\n", (long long) pos, T, n_pre, now_ms() - t0);
            }
            return true;
        }
        // FLE 2.1 W8b: more than 8 rows (the library's MT): the pending rows first as a window of their own (one output row, overwritten below), committed
        // at once, then this ubatch alone.  A failure before the commit leaves FLE's cells as they were (pending rows and all): FLE computes the ubatch.
        int run_pre = n_pre, run_rows = n_rows;
        if (n_pre > 0 && n_rows > 8) {
            fle_basalt_window_step_args pa{};
            pa.pos = (int32_t) g.own_pos;
            pa.n_rows = n_pre;
            pa.n_out0 = n_pre - 1;
            pa.n_vocab = kVocab;
            pa.embd = embd_p;
            pa.ple_embd = ple_p;
            pa.logits_dev = (float *) tl->data;
            mc_before_window();
            const int rp = api->window_run(g.bctx, &pa);
            mc_after_window();
            const int rc = rp == FLE_BASALT_OK ? api->window_commit(g.bctx, n_pre) : rp;
            if (rc != FLE_BASALT_OK) {
                std::fprintf(stderr, "fle-basalt replace: the pending rows' window failed at position %lld (%d rows, %d): %s; FLE computes this ubatch\n", (long long) g.own_pos,
                             n_pre, rc, api->last_error ? api->last_error() : "?");
                g.n_pre = 0;
                g.own_pos = -1;
                g.own_mem = nullptr;
                return false;
            }
            g.own_pos += n_pre;
            run_pre = 0;
            run_rows = T;
            if (++g.n_split <= 2) {
                std::fprintf(stderr, "fle-basalt replace: split hand-over at position %lld: %d pending rows as their own window, then %d rows (W8b)\n", (long long) pos, n_pre, T);
            }
        }
        fle_basalt_window_step_args a{};
        a.pos = (int32_t) g.own_pos;
        a.n_rows = run_rows;
        a.n_out0 = run_pre;
        a.n_vocab = kVocab;
        a.embd = embd_p + (size_t) (n_pre - run_pre) * kEmbd;
        a.ple_embd = ple_p + (size_t) (n_pre - run_pre) * kEmbd;
        a.logits_dev = (float *) tl->data;
        // h rows (FLE's h_nextn: the hyper-connection residual after the last layer) for the MTP draft: the device buffer (one row per batch row) and/or the graph's own tensor
        const bool dev = lctx.cparams.embeddings_nextn_dev && lctx.h_nextn_dev != nullptr;
        if (dev) {
            const ggml_tensor * hd = lctx.h_nextn_dev;
            if (hd->ne[0] != 8192 || hd->type != GGML_TYPE_F32 || hd->data == nullptr || ubatch.data == nullptr || (int) ubatch.data->batch_idxs.size() != T) {
                std::fprintf(stderr, "fle-basalt replace: FATAL: the h_nextn device buffer is not F32 [8192, rows] or the batch rows are unknown\n");
                std::abort();
            }
            for (int i = 0; i < T; ++i) {
                a.h_rows[0][i] = (float *) ((char *) hd->data + (size_t) ubatch.data->batch_idxs[(size_t) i] * hd->nb[1]);
            }
        }
        ggml_tensor * th = lctx.cparams.embeddings_nextn && !dev && res != nullptr ? res->get_h_nextn() : nullptr;
        if (th != nullptr) {
            if (th->ne[0] != 8192 || th->type != GGML_TYPE_F32 || th->data == nullptr || th->ne[1] < T) {
                std::fprintf(stderr, "fle-basalt replace: FATAL: the h_nextn tensor of the graph is not F32 [8192, rows]\n");
                std::abort();
            }
            for (int i = 0; i < T; ++i) {
                a.h_rows[1][i] = (float *) ((char *) th->data + (size_t) i * th->nb[1]);
            }
        }
        // V2f: candidate lists instead of the whole logits rows on the host (FLE_BASALT_KAND=1, FLE_BASALT_KAND_N candidates, default 32) and the bundled head (FLE_BASALT_KOPF=1)
        static const int kand_cfg = [] {
            if (!env_is("FLE_BASALT_KAND", "1")) {
                return 0;
            }
            const char * n = std::getenv("FLE_BASALT_KAND_N");
            const int k = n != nullptr ? std::atoi(n) : 32;
            const int kk = std::max(1, std::min(k, (int) FLE_BASALT_CAND_MAX));
            std::fprintf(stderr, "fle-basalt replace: V2f candidate lists on, %d per output row (FLE_BASALT_KAND_N)%s\n", kk,
                         env_is("FLE_BASALT_KAND_PRUEF", "1") ? ", every list checked against the whole row (FLE_BASALT_KAND_PRUEF=1)" : "");
            return kk;
        }();
        static const int kopf_cfg = [] {
            const bool on = env_is("FLE_BASALT_KOPF", "1");
            if (on) {
                std::fprintf(stderr, "fle-basalt replace: V2f bundled window head on (FLE_BASALT_KOPF=1)\n");
            }
            return on ? 1 : 0;
        }();
        a.n_cand = kand_cfg;
        a.kopf = kopf_cfg;
        fr.n_cand = kand_cfg;   // FLE_BASALT_FRUEH: the window launched ahead asks for the same
        fr.kopf = kopf_cfg;
        const double t_lib0 = now_ms();
        g.ms_rows += t_lib0 - t_sync_end;
        fle_ple_fenster_zeit(t_lib0 - t_sync_end, n_rows);   // FLE_PLE_ANSAGE: did the n-gram rows come from the disk?
        mc_before_window();   // Marble MoE: FLE's slot maps to Basalt if FLE's own graph changed them
        const int r = api->window_run(g.bctx, &a);
        mc_after_window();    // Marble MoE: Basalt's fills to FLE's LRU (also after a wait_abort: FLE then computes from its slot maps)
        g.ms_lib += now_ms() - t_lib0;
        if (r == FLE_BASALT_E_WAIT) {
            // S6: the window hit a wait_abort in every attempt (the library rolls back and reruns it itself first).  FLE computes this ubatch only where that is sound after
            // apply(): with pending rows FLE's recurrent row is still the hand-over's (drop the ownership), without rs_replay a write-back is enough.  With rs_replay and no pending
            // rows FLE's graph of this ubatch was built to replay rows Basalt holds: no sound way back, so this stays fatal.
            ++g.n_wait;
            std::fprintf(stderr, "fle-basalt replace: %s at position %lld (T = %d, %d pending rows): %s\n", run_pre > 0 || !g.replay ? "wait_abort, FLE computes this ubatch" : "FATAL: wait_abort",
                         (long long) pos, T, run_pre, api->last_error ? api->last_error() : "?");
            if (run_pre > 0) {
                g.n_pre = 0;
                g.own_pos = -1;
                g.own_mem = nullptr;
            } else if (!g.replay) {
                release_ownership("wait_abort", pos);
            } else {
                std::abort();
            }
            g.pause = g.wait_pause;
            return false;
        }
        if (r != FLE_BASALT_OK) {
            std::fprintf(stderr, "fle-basalt replace: FATAL: Basalt step failed at position %lld (%d): %s\n", (long long) pos, r, api->last_error ? api->last_error() : "?");
            std::abort();
        }
        if (a.plan_err != 0) {
            std::fprintf(stderr, "fle-basalt replace: %s: expert plan error word %d at position %lld%s\n", g.mc != nullptr ? "FATAL (moe-cache)" : "warning", a.plan_err,
                         (long long) pos, a.plan_err == 3 ? " (moe-hybrid: FLE's CPU pool did not answer in time)" : "");
            if (g.mc != nullptr) {
                std::abort();   // with the MoE cache a plan error means a layer computed no experts: never go on with such rows
            }
        }
        if (a.n_cand > 0 && a.cand != nullptr && T <= 32) {
            // V2f: keep the lists of the T output rows (= rows of FLE's logits tensor) for llama_context::decode, which then leaves the rows on the device
            const int k = a.n_cand;
            g.kand_ids.resize((size_t) T * k);
            g.kand_vals.resize((size_t) T * k);
            g.kand_bad = 0;
            for (int j = 0; j < T; ++j) {
                const int32_t * row = a.cand + (size_t) j * a.cand_stride;
                std::memcpy(g.kand_ids.data() + (size_t) j * k, row, (size_t) k * sizeof(int32_t));
                std::memcpy(g.kand_vals.data() + (size_t) j * k, row + FLE_BASALT_CAND_MAX, (size_t) k * sizeof(float));
                if (row[2 * FLE_BASALT_CAND_MAX] != 0) {
                    g.kand_bad |= 1u << j;
                    ++g.n_kand_nan;
                }
            }
            g.kand_ctx = &lctx;
            g.kand_n = k;
            g.rows_ctx = &lctx;
            g.rows_dst = a.logits_dev;
            g.kand_rows = T;
            ++g.n_kand_win;
            g.n_kand_rows += (uint64_t) T;
        }
        g.n_pre = 0;
        if (run_rows == 1) {
            g.own_pos = pos + 1;
        } else {
            g.win_n = run_rows;     // own_pos stays at the first row of the window; the next ubatch (or a seq_rm / event) commits it
            g.win_cut = -1;
            ++g.n_win;
            g.n_win_rows += (uint64_t) run_rows;
        }
        ++g.n_replaced;
        g.ms_run += now_ms() - t0;
        return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "fle-basalt replace: FATAL: exception in the Basalt step: %s\n", e.what());
        std::abort();
    }
}

// FLE_BASALT_PROMPT_VORAUS: tokens [0, n) = the whole prompt of sequence 0, index = position.  n = 0: only "prompts will be announced" (the second buffer comes with the first
// one).  tokens == nullptr with n < 0: forget it and wait for the job (before the model is freed)
void fle_basalt_prompt_next(const llama_context * lctx, const int32_t * tokens, int32_t n) {
    auto & v = g.vor;
    if (n < 0) {
        if (v.th.joinable()) {
            v.th.join();
        }
        v.start = v.pos0 = -1;
        v.wunsch.clear();
        v.model = nullptr;
        return;
    }
    if (mode() != 2 || !prompt_s1b() || g.broken || (g.inited && g.ctx_key != (const void *) lctx) || !voraus_on()) {
        return;
    }
    v.an = true;
    if (tokens == nullptr || n <= 0) {
        return;
    }
    if (v.wunsch.size() != (size_t) n || std::memcmp(v.wunsch.data(), tokens, (size_t) n * sizeof(int32_t)) != 0) {
        if (v.th.joinable()) {   // a job of the last prompt reads the old tokens
            v.th.join();
        }
        v.pos0 = -1;
        v.wunsch.assign(tokens, tokens + n);
    }
}

uint32_t fle_basalt_prompt_ub_reserve() {
    // at least 64: a ubatch must hold more than the n_rs_seq + 1 tail rows that stay together
    static const uint32_t rows = [] {
        const char * e = std::getenv("FLE_BASALT_PROMPT_UB_RESERVE");
        const long v = e != nullptr ? std::atol(e) : 0;
        return v > 0 ? (uint32_t) std::max(64L, std::min(v, 32768L)) : (uint32_t) 1024;
    }();
    return rows;
}

bool fle_basalt_replace_run(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res) {
    const bool done = replace_run_basalt(lctx, ubatch, res);
    if (!done) {
        fle_basalt_state_wait();   // FLE_CKPT_ASYNC: FLE's own graph follows
    }
    return done;
}

uint32_t fle_basalt_prompt_ub() {
    static const uint32_t rows = [] {
        const char * e = std::getenv("FLE_BASALT_PROMPT_UB");
        const long v = e != nullptr ? std::atol(e) : 0;
        if (v <= 0) {
            return (uint32_t) 0;
        }
        const fle_basalt_api * api = mode() == 2 && prompt_s1b() ? fle_basalt_get() : nullptr;
        if (api == nullptr || api->prompt_run == nullptr) {
            std::fprintf(stderr, "fle-basalt replace: FLE_BASALT_PROMPT_UB needs FLE_BASALT=1, FLE_BASALT_PROMPT=2 and the library: off\n");
            return (uint32_t) 0;
        }
        const uint32_t ub = (uint32_t) std::min(v, 32768L);
        std::fprintf(stderr, "fle-basalt replace: prompt ubatches of up to %u rows for the prompt chain, FLE's own graph reserved for %u (FLE_BASALT_PROMPT_UB, _RESERVE)\n", ub,
                     fle_basalt_prompt_ub_reserve());
        return ub;
    }();
    return g.inited ? 0 : rows;   // Basalt serves one context per process: a later one keeps -ub
}

// The conditions of replace_pre that can be read from the batch.  The first prompt ubatch of the process always answers 0: it runs at the small size and builds the chain for the
// large one, so a card without the memory for it shows that before a large ubatch exists.  What only the pre-hook sees (cells, pending rows) ends in a second split (decode).
int fle_basalt_prompt_takes(const llama_context & lctx, const llama_batch & batch) {
    if (g.broken || g.prompt_chain_off) {
        return -1;
    }
    if (!g.inited || g.ctx_key != &lctx || !g.prompt_chain_ok || g.pause > 0 || lctx.cparams.embeddings || nur_fles_graph(lctx) != nullptr) {
        return 0;
    }
    if (batch.n_tokens < 1 || batch.token == nullptr || batch.embd != nullptr || batch.pos == nullptr || batch.pos[0] < 0 || batch.n_seq_id == nullptr || batch.seq_id == nullptr ||
        batch.logits == nullptr) {
        return 0;
    }
    for (int32_t i = 0; i < batch.n_tokens; ++i) {   // sequence 0 only, no output but the last row (the logits of all rows stay at the small size)
        if (batch.n_seq_id[i] != 1 || batch.seq_id[i][0] != 0 || (batch.logits[i] != 0 && i != batch.n_tokens - 1)) {
            return 0;
        }
    }
    return 1;
}

void fle_basalt_prompt_resplit() {
    g.cur = std::move(g.prev);   // record_ubatch shifts it back when the first small ubatch arrives
    g.prev = shadow_state::ub_rec{};
}

// V2f: the candidate lists of the ubatch that just ran on this context (0 = none: FLE's graph computed it, the lists are off, or the row count differs)
int32_t fle_basalt_kand_get(const llama_context * lctx, int64_t n_rows, const int32_t ** ids, const float ** vals, uint32_t * bad) {
    if (g.kand_n <= 0 || g.kand_ctx != (const void *) lctx || g.kand_rows != n_rows) {
        return 0;
    }
    *ids = g.kand_ids.data();
    *vals = g.kand_vals.data();
    *bad = g.kand_bad;
    return g.kand_n;
}

bool fle_basalt_kand_pruef() {
    static const bool on = env_is("FLE_BASALT_KAND_PRUEF", "1");
    return on;
}

void fle_basalt_kand_whole_rows(const llama_context * lctx) {
    if (g.rows_dst == nullptr || g.rows_ctx != (const void *) lctx) {
        return;
    }
    float * dst = g.rows_dst;
    g.rows_dst = nullptr;
    const fle_basalt_api * api = fle_basalt_get();
    if (api == nullptr || api->window_rows == nullptr || g.bctx == nullptr) {
        return;   // a library without the two-stage head wrote whole rows
    }
    const int r = api->window_rows(g.bctx, dst);
    if (r < 0) {
        std::fprintf(stderr, "fle-basalt replace: FATAL: the whole logits rows of the last window failed (%d): %s\n", r, api->last_error ? api->last_error() : "?");
        std::abort();   // the tensor holds no logits of these rows: never go on with them
    }
}

void fle_basalt_kand_note_flush() {
    ++g.n_kand_flush;
}

// FLE_BASALT_KAND_PRUEF=1: every list against the whole row, in the order of FLE_SAMPLE_TOPK's host scan (logit descending, smaller id first; float compare, so -0 == +0)
void fle_basalt_kand_check(const float * logits, int64_t n_rows, int32_t n_vocab, int32_t n, const int32_t * ids, const float * vals, uint32_t bad) {
    static std::vector<int32_t> ord;
    for (int64_t j = 0; j < n_rows; ++j) {
        if ((bad >> j) & 1u) {
            continue;
        }
        const float * l = logits + (size_t) j * n_vocab;
        ord.resize((size_t) n_vocab);
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + n, ord.end(), [l](int32_t x, int32_t y) { return l[x] > l[y] || (!(l[y] > l[x]) && x < y); });
        int diff = -1;
        for (int i = 0; i < n && diff < 0; ++i) {
            const float v = l[ord[(size_t) i]];
            if (ids[(size_t) j * n + i] != ord[(size_t) i] || std::memcmp(&v, &vals[(size_t) j * n + i], sizeof(float)) != 0) {
                diff = i;
            }
        }
        ++g.n_kand_pruef_rows;
        if (diff >= 0) {
            ++g.n_kand_pruef_diff;
            if (g.n_kand_pruef_diff <= 10) {
                std::fprintf(stderr, "fle-basalt V2f check: row %lld differs at rank %d: list id %d (%.9g), host id %d (%.9g)\n", (long long) j, diff, ids[(size_t) j * n + diff],
                             (double) vals[(size_t) j * n + diff], ord[(size_t) diff], (double) l[ord[(size_t) diff]]);
            }
        }
    }
}

namespace {

void dump_state(llama_memory_hybrid_idx * hy, int kind) {
    const char * prefix = std::getenv("FLE_BASALT_DUMP_STATE");
    if (prefix == nullptr || kind != FLE_BASALT_EV_STATE_WRITE) {
        return;
    }
    llama_memory_recurrent * rc = hy->get_mem_recr();
    int rs_cell = -1;
    for (uint32_t i = 0; i < rc->size; ++i) {
        if (rc->cells[i].has_seq_id(0)) {
            rs_cell = (int) i;
            break;
        }
    }
    if (rs_cell < 0) {
        return;
    }
    const std::string path = std::string(prefix) + "." + std::to_string(g.n_dumps++) + ".bin";
    FILE * f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        return;
    }
    std::vector<float> buf;
    auto put = [&](ggml_tensor * t, size_t nfl) {
        buf.resize(nfl);
        ggml_backend_tensor_get(t, buf.data(), (size_t) rs_cell * t->nb[1], nfl * sizeof(float));
        std::fwrite(buf.data(), sizeof(float), nfl, f);
    };
    for (int il = 0; il < kNLayer; ++il) {
        if (il % 4 != 3) {
            put(rc->s_l[il], 524288);
            put(rc->r_l[il], 24576);
        }
    }
    put(rc->p_l[1], 73728);
    // the last 300 cells of the K/V and indexer caches of the 10 QSA layers (rows as stored, f16 or q8_0): the cells the Basalt double write fills during decode
    {
        const int64_t last = rc->cells[rs_cell].pos;   // last position of the sequence = its cell index (cell == position)
        const int64_t n = std::min<int64_t>(300, last + 1), c0 = last + 1 - n;
        std::fwrite(&c0, sizeof(c0), 1, f);
        std::fwrite(&n, sizeof(n), 1, f);
        std::vector<uint8_t> cb;
        auto putc_ = [&](const ggml_tensor * t) {
            cb.resize((size_t) n * t->nb[1]);
            ggml_backend_tensor_get(t, cb.data(), (size_t) c0 * t->nb[1], cb.size());
            std::fwrite(cb.data(), 1, cb.size(), f);
        };
        for (int il = 3; il < kNLayer; il += 4) {
            const auto * lk = find_layer(hy->get_mem_attn(), il);
            const auto * li = find_layer(hy->get_mem_idx(), il);
            putc_(lk->k);
            putc_(lk->v);
            putc_(li->k);
        }
    }
    std::fclose(f);
    std::fprintf(stderr, "fle-basalt: recurrent state of the sequence dumped to %s (cell pos %lld)\n", path.c_str(), (long long) rc->cells[rs_cell].pos);
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------- FLE_CKPT_ASYNC
// The state of a checkpoint (llama_state_seq_get_data_ext with PARTIAL_ONLY) into page-locked memory without holding up the device: the same bytes in the same order, but the
// tensors are read with a ggml backend of its own, that is on a stream of its own.  Everything that writes them later calls fle_basalt_state_wait() first.
namespace {
struct state_copy_t {
    ggml_backend_t backend = nullptr;   // never freed: CUDA may be gone before this object
    bool           off = false, checked = false;
    std::mutex     mu;
    bool           busy = false;        // copies may still be under way (under mu)
} gk;

class io_write_async : public llama_io_write_i {
public:
    struct piece {
        const ggml_tensor * t;
        uint8_t *           dst;
        size_t              offset, size;
    };
    std::vector<piece> pieces;

    io_write_async(uint8_t * p, size_t len) : ptr(p), left(len) {}

    void write(const void * src, size_t size) override {
        std::memcpy(take(size), src, size);
    }
    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        pieces.push_back({ tensor, take(size), offset, size });
    }
    size_t n_bytes() override {
        return n;
    }

protected:
    uint8_t * take(size_t size) {
        if (size > left) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        uint8_t * p = ptr;
        ptr += size;
        left -= size;
        n += size;
        return p;
    }
    uint8_t * ptr;
    size_t    left, n = 0;
};
}  // namespace

// ---------------------------------------------------------------------------------------------------------------- FLE_PROMPT_SCHNITTFREI
namespace {
// the places only: nothing is written
class io_write_plan : public io_write_async {
public:
    using io_write_async::io_write_async;
    void write(const void * /*src*/, size_t size) override {
        take(size);
    }
};
class io_write_count : public llama_io_write_i {
public:
    void write(const void * /*src*/, size_t size) override { n += size; }
    void write_tensor(ggml_tensor * /*tensor*/, size_t /*offset*/, size_t size) override { n += size; }
    size_t n_bytes() override { return n; }
private:
    size_t n = 0;
};

struct marken_t {
    struct marke {
        int64_t   pos;               // tokens
        uint8_t * dst;
        size_t    bytes = 0;         // > 0: saved
    };
    const void *        ctx = nullptr;
    int32_t             seq = 0;
    size_t              size = 0;
    std::vector<marke>  v;
    void             (* warten)(void *, int32_t) = nullptr;
    void *              user = nullptr;
    size_t              groesse = 0;     // bytes of a state, once a sequence was there to count them
    bool                aus = false;
    // the call under way
    llama_memory_hybrid_idx *     hy = nullptr;
    std::vector<int32_t>          rows, k_of;
    std::vector<fle_basalt_cells> cells;
    // the first state saved after the last row of a call is compared with the checkpoint the server makes there in the ordinary way (its warm-up)
    bool                geprueft = false;
    const uint8_t *     prf_dst = nullptr;
    int64_t             prf_pos = -1;
} gx;

// what llama_state_seq_get_data_ext(PARTIAL_ONLY) writes for the sequence with its first n_tok tokens, its recurrent row as a write-back leaves it (nothing pending).  No memory
// event and no access to the device: only the places of the tensors come out (io.pieces)
bool state_layout(llama_memory_hybrid_idx * hy, int32_t seq, int64_t n_tok, llama_io_write_i & io) {
    llama_memory_recurrent * rc = hy->get_mem_recr();
    int zelle = -1;
    for (uint32_t i = 0; i < rc->size; ++i) {
        if (rc->cells[i].has_seq_id(seq)) {
            if (zelle >= 0) {
                return false;
            }
            zelle = (int) i;
        }
    }
    if (zelle < 0 || n_tok < 1) {
        return false;
    }
    auto & c = rc->cells[(size_t) zelle];
    const auto pos  = c.pos;
    const auto pend = c.rs_pend;
    c.pos     = (llama_pos) (n_tok - 1);
    c.rs_pend = 0;
    bool ok = true;
    try {
        const uint32_t     magic = 0xaf143cd8;   // as fle_basalt_state_async
        const llama_seq_id s     = seq;
        io.write(&magic, sizeof(magic));
        io.write(&s, sizeof(s));
        hy->llama_memory_hybrid::state_write(io, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);   // (not the override: that one writes Basalt's state back)
        if (hy->get_mem_idx() != nullptr) {
            hy->get_mem_idx()->state_write(io, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        }
    } catch (const std::exception &) {
        ok = false;
    }
    c.pos     = pos;
    c.rs_pend = pend;
    return ok;
}

void marken_aus(const char * why) {
    if (!gx.aus) {
        gx.aus = true;
        std::fprintf(stderr, "fle-basalt replace: no states inside prompt ubatches (%s): prompts are cut at the checkpoints again (FLE_PROMPT_SCHNITTFREI)\n", why);
    }
}

// the library asks before it writes state k of the call: nobody reads that memory any more, and the bytes around the tensors go in now
void marken_frei(void * /*user*/, int32_t k) {
    const int i = gx.k_of[(size_t) k];
    if (gx.warten != nullptr) {
        gx.warten(gx.user, i);
    }
    io_write_async io(gx.v[(size_t) i].dst, gx.size);
    if (!state_layout(gx.hy, gx.seq, gx.v[(size_t) i].pos, io)) {
        std::fprintf(stderr, "fle-basalt replace: FATAL: the recurrent row of the sequence is gone while its prompt is read\n");
        std::abort();
    }
}

void marken_vor(llama_memory_hybrid_idx * hy, int64_t p0, fle_basalt_prompt_args & pa) {
    gx.rows.clear();
    gx.k_of.clear();
    gx.cells.clear();
    gx.hy = hy;
    llama_memory_recurrent * rc = hy->get_mem_recr();
    for (size_t i = 0; i < gx.v.size() && !gx.aus; ++i) {
        const auto & m = gx.v[i];
        if (m.bytes > 0 || m.pos <= p0 || m.pos > p0 + pa.n_rows) {
            continue;
        }
        io_write_plan io(m.dst, gx.size);
        fle_basalt_cells c{};
        c.replay = g.replay ? 1 : 0;
        int n_gdn = 0;
        if (state_layout(hy, gx.seq, m.pos, io)) {
            for (const auto & p : io.pieces) {
                for (int il = 0; il < kNLayer; ++il) {
                    if (p.t == rc->s_l[il] && p.size == 524288 * sizeof(float)) {
                        c.s[il] = p.dst;
                        ++n_gdn;
                    } else if (p.t == rc->r_l[il] && p.size == rc->r_l[il]->nb[1]) {
                        c.r[il] = p.dst;
                        ++n_gdn;
                    } else if (p.t == rc->p_l[il] && il == 1 && p.size == rc->p_l[il]->nb[1]) {
                        c.ple_hist = p.dst;
                    }
                }
            }
        }
        if (n_gdn != 60 || c.ple_hist == nullptr) {   // 30 GDN layers, two rows each
            marken_aus("the bytes of a checkpoint are not the ones expected");
            gx.rows.clear();
            return;
        }
        gx.rows.push_back((int32_t) (m.pos - p0));
        gx.k_of.push_back((int32_t) i);
        gx.cells.push_back(c);
    }
    if (!gx.rows.empty()) {
        pa.n_save     = (int32_t) gx.rows.size();
        pa.save_rows  = gx.rows.data();
        pa.save_cells = gx.cells.data();
        pa.save_ready = marken_frei;
    }
}

void marken_nach(const fle_basalt_prompt_args & pa) {
    for (int k = 0; k < pa.n_save; ++k) {
        auto & m = gx.v[(size_t) gx.k_of[(size_t) k]];
        m.bytes = gx.groesse;
        ++g.n_prompt_save;
        if (!gx.geprueft && gx.rows[(size_t) k] == pa.n_rows) {
            gx.prf_dst = m.dst;
            gx.prf_pos = m.pos;
        }
    }
}

// dst: the checkpoint just made in the ordinary way at the position of prf_dst (both complete).  Everything a restore reads must be the same; the columns of pending rows are
// whatever FLE's row held and are not read back (nothing is pending)
void marken_pruefen(llama_memory_hybrid_idx * hy, const io_write_async & io, const uint8_t * dst, size_t n) {
    gx.geprueft = true;
    llama_memory_recurrent * rc = hy->get_mem_recr();
    size_t at = 0, bad = 0, n_cmp = 0;
    const auto cmp = [&](size_t a, size_t len) {
        n_cmp += len;
        bad += std::memcmp(dst + a, gx.prf_dst + a, len) != 0;
    };
    for (const auto & p : io.pieces) {
        const size_t off = (size_t) (p.dst - dst);
        cmp(at, off - at);
        size_t len = 0;   // the pending inputs of rs_replay (spk, spv, spgb)
        for (int il = 0; il < kNLayer; ++il) {
            len = p.t == rc->s_l[il] ? p.size : p.t == rc->r_l[il] ? 24576 * sizeof(float) : p.t == rc->p_l[il] ? 73728 * sizeof(float) : len;
        }
        cmp(off, len);
        at = off + p.size;
    }
    cmp(at, n - at);
    if (bad != 0) {
        marken_aus("the first one differs from a checkpoint made the ordinary way");
    } else {
        std::fprintf(stderr, "fle-basalt replace: states of checkpoints are saved inside prompt ubatches, the first one is the same as a checkpoint's (%.1f MiB compared, FLE_PROMPT_SCHNITTFREI)\n",
                     n_cmp / 1048576.0);
    }
}
}  // namespace

int fle_basalt_marken_bereit(llama_context & lctx, int32_t seq_id, int64_t n_past, size_t * bytes, size_t * zeile) {
    const fle_basalt_api * api = mode() == 2 ? fle_basalt_get() : nullptr;
    if (gx.aus || api == nullptr || api->caps == nullptr || (api->caps() & FLE_BASALT_CAPS_SAVE) == 0 || !g.inited || g.broken || g.ctx_key != (const void *) &lctx || seq_id != 0 ||
        !prompt_s1b() || g.prompt_chain_off || !g.prompt_chain_ok || g.pause > 0 || lctx.cparams.embeddings || nur_fles_graph(lctx) != nullptr || !lctx.sampling.samplers.empty()) {
        return 0;
    }
    auto * hy = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
    if (hy == nullptr || (g.own_pos >= 0 && g.own_mem != hy)) {
        return 0;
    }
    if (g.own_pos < 0) {   // the next prompt ubatch starts with a hand-over: would it find the cells as it needs them?
        fle_basalt_cells cells{};
        int rs_cell = -1;
        std::string why;
        if (build_cells(hy, n_past, true, cells, rs_cell, why) != 0) {
            return 0;
        }
    }
    io_write_count io;
    if (state_layout(hy, seq_id, std::max<int64_t>(1, n_past), io)) {
        gx.groesse = io.n_bytes();
    }
    *bytes = gx.groesse;   // (the same for every position; a new prompt at position 0 has no recurrent cell yet)
    *zeile = lctx.h_nextn_dev != nullptr ? lctx.h_nextn_dev->nb[1] : 0;
    return gx.groesse > 0 ? 1 : 0;
}

void fle_basalt_marken(const llama_context * lctx, int32_t seq_id, int32_t n, const int32_t * n_tokens, uint8_t * const * dst, size_t size, void (*warten)(void *, int32_t), void * user) {
    gx.v.clear();
    gx.ctx    = lctx;
    gx.seq    = seq_id;
    gx.size   = size;
    gx.warten = warten;
    gx.user   = user;
    gx.prf_dst = nullptr;   // the memory is used again
    for (int32_t i = 0; i < n && size == gx.groesse; ++i) {
        gx.v.push_back({ n_tokens[i], dst[i] });
    }
}

size_t fle_basalt_marke(const llama_context * lctx, int32_t i) {
    return gx.ctx == (const void *) lctx && i >= 0 && (size_t) i < gx.v.size() ? gx.v[(size_t) i].bytes : 0;
}

size_t fle_basalt_state_klein(llama_context & lctx, int32_t seq_id, int64_t n_tokens, uint8_t * dst, size_t size) {
    auto * hy = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
    if (hy == nullptr) {
        return 0;
    }
    io_write_async io(dst, size);
    return state_layout(hy, seq_id, n_tokens, io) && io.pieces.empty() ? io.n_bytes() : 0;
}

void fle_basalt_state_wait() {
    std::lock_guard<std::mutex> lock(gk.mu);
    if (gk.busy) {
        ggml_backend_synchronize(gk.backend);
        gk.busy = false;
    }
}

// 0: not done (switched off, not the context of the hooks, no backend): the caller takes llama_state_seq_get_data_ext.  Else the bytes, complete after fle_basalt_state_wait()
size_t fle_basalt_state_async(llama_context & lctx, uint8_t * dst, size_t size, int32_t seq_id, uint32_t flags) {
    static const bool on = !env_is("FLE_CKPT_ASYNC", "0");
    if (!on || gk.off || mode() != 2 || !g.inited || g.broken || g.ctx_key != (const void *) &lctx || lctx.memory == nullptr || (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != 0) {
        return 0;   // without the hooks nobody would wait for the copies
    }
    lctx.synchronize();
    io_write_async io(dst, size);
    try {
        const uint32_t     magic = 0xaf143cd8;   // io_magic of llama-context.cpp; the first copy is compared with llama_context's own (below)
        const llama_seq_id seq   = seq_id;
        io.write(&magic, sizeof(magic));
        io.write(&seq, sizeof(seq));
        lctx.state_seq_write_data(io, seq, flags);   // Basalt's state is written back in here (fle_basalt_memory_event) and waited for
    } catch (const std::exception & e) {
        std::fprintf(stderr, "fle-basalt replace: checkpoint copy beside the device: %s\n", e.what());
        gk.off = true;
        return 0;
    }
    ggml_backend_dev_t dev = nullptr;
    for (const auto & p : io.pieces) {
        ggml_backend_buffer_t buf = p.t->view_src != nullptr ? p.t->view_src->buffer : p.t->buffer;
        if (dev == nullptr && buf != nullptr && !ggml_backend_buffer_is_host(buf)) {
            dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf));
        }
    }
    if (gk.backend == nullptr && dev != nullptr) {
        gk.backend = ggml_backend_dev_init(dev, nullptr);
    }
    if (dev == nullptr || gk.backend == nullptr) {
        gk.off = true;
        return 0;
    }
    ggml_backend_dev_t own = ggml_backend_get_device(gk.backend);
    {
        std::lock_guard<std::mutex> lock(gk.mu);
        for (const auto & p : io.pieces) {
            ggml_backend_buffer_t buf = p.t->view_src != nullptr ? p.t->view_src->buffer : p.t->buffer;
            if (p.size == 0) {
                continue;
            }
            if (ggml_backend_buffer_is_host(buf) || ggml_backend_buffer_get_type(buf) != ggml_backend_dev_buffer_type(own)) {
                ggml_backend_tensor_get(p.t, p.dst, p.offset, p.size);
            } else {
                ggml_backend_tensor_get_async(gk.backend, p.t, p.dst, p.offset, p.size);
                gk.busy = true;
            }
        }
    }
    if (!gk.checked) {   // once, in the server's warm-up: byte for byte what llama_context writes
        gk.checked = true;
        fle_basalt_state_wait();
        std::vector<uint8_t> ref(size);
        const size_t n = lctx.state_seq_get_data(seq_id, ref.data(), size, flags);
        if (n != io.n_bytes() || std::memcmp(ref.data(), dst, n) != 0) {
            gk.off = true;
            std::fprintf(stderr, "fle-basalt replace: the checkpoint copy beside the device differs from llama_context's (%zu / %zu bytes): off (FLE_CKPT_ASYNC)\n", io.n_bytes(), n);
            std::memcpy(dst, ref.data(), n);
            return n;
        }
        std::fprintf(stderr, "fle-basalt replace: checkpoint copies run beside the device, %.1f MiB each, the first one checked (FLE_CKPT_ASYNC)\n", n / 1048576.0);
    }
    if (!gx.geprueft && gx.prf_dst != nullptr && seq_id == gx.seq && io.n_bytes() == gx.groesse) {
        auto * hy = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
        if (hy != nullptr && hy->get_mem_recr()->seq_pos_max(seq_id) + 1 == gx.prf_pos) {
            fle_basalt_state_wait();
            marken_pruefen(hy, io, dst, io.n_bytes());
        }
        gx.prf_dst = nullptr;
    }
    return io.n_bytes();
}

void fle_basalt_memory_event(const llama_memory_hybrid_idx * mem_c, int kind, int seq_id, int p0, int p1) {
    if (mode() == 2) {
        fle_basalt_state_wait();   // FLE_CKPT_ASYNC: most events change or clear the row
    }
    auto * hy = const_cast<llama_memory_hybrid_idx *>(mem_c);
    if (mode() == 2 && g.own_pos >= 0 && g.own_mem == hy) {
        bool keep_ownership = false;
        if (kind == FLE_BASALT_EV_SEQ_RM && (seq_id == 0 || seq_id < 0)) {
            // S4: the server cuts the draft rows that were not accepted with seq_rm(0, p0, -1).  What Basalt holds: the committed state (own_pos tokens) and an open window of win_n rows.
            const int64_t end = g.own_pos + g.win_n;            // first position Basalt does not hold
            const int64_t lo = p0 < 0 ? 0 : p0;
            const bool to_end = p1 < 0;
            // V2w (Marble, Pruefrunde, 14.12.2026), FLE_BASALT_COMMIT_NEBEN=1: the server's seq_rm(0, pos_next, -1) right after the acceptance names n_keep (lo == end: every row
            // kept).  The commit is issued here instead of with the next ubatch; the library runs it on its own stream beside the draft that the server computes next.  The next
            // ubatch then finds no open window and own_pos == its first position (the existing check below stays the guard).  Default off: the commit follows the next ubatch.
            static const bool commit_neben = std::getenv("FLE_BASALT_COMMIT_NEBEN") != nullptr && std::strcmp(std::getenv("FLE_BASALT_COMMIT_NEBEN"), "0") != 0;
            if (commit_neben && to_end && g.win_n > 0 && g.replay && lo > g.own_pos && lo <= end) {
                commit_window((int) (lo - g.own_pos), "seq_rm after the acceptance (V2w)");
                ++g.n_commit_early;
                keep_ownership = true;
            } else if (to_end && lo >= end) {
                keep_ownership = true;                            // nothing of ours is removed
            } else if (to_end && g.win_n > 0 && lo > g.own_pos && lo < end && g.replay) {
                g.win_cut = (int) (lo - g.own_pos);               // partial rollback inside the window: the commit follows with the next ubatch (FLE's own seq_rm keeps rs_pend / rs_max in step)
                keep_ownership = true;
            }
        }
        if (!keep_ownership) {
            release_ownership(kind == FLE_BASALT_EV_STATE_WRITE ? "state_write (checkpoint / prefix cache)" : "memory change (seq_rm, clear, seq_cp, ...)");
        }
    }
    if (mode() == 2 || mode() == 3) {
        dump_state(hy, kind);
    }
}

// ---------------------------------------------------------------------------------------------------------------- V2b (Marble): MTP draft shadow
// FLE_BASALT_MTP=schatten (with FLE_BASALT=1 and -ctkd q8_0 -ctvd q8_0): after every ubatch of the MTP draft context Basalt computes the same rows with its kernels
// (fle_basalt_mtp_shadow_step: same input h rows, same token embeddings, reads the draft context's q8_0 cells of layer 40, writes nothing) and the two are compared:
// top-1 over FLE's draft shortlist, the logits' largest difference, h_nextn relative L2.  FLE's draft is used as always; nothing of Basalt flows back.
namespace {
struct mtp_shadow_state {
    bool tried = false, ready = false;
    std::vector<fle_basalt_tensor> tv;
    uint64_t calls = 0, rows = 0, top1_same = 0, skipped = 0, failed = 0;
    double sum_rel_h = 0, max_rel_h = 0, sum_rel_logit = 0;
    std::vector<float> fle_logits, bas_logits, fle_h, bas_h, embd;
    FILE * log = nullptr;
    ~mtp_shadow_state() {
        if (ready || failed > 0) {
            std::fprintf(stderr, "fle-basalt mtp shadow summary: %llu draft ubatches, %llu rows compared, top-1 same %.2f %%, h_nextn rel. L2 mean %.3e max %.3e, "
                         "logits max |diff| / max |logit| mean %.3e, %llu ubatches skipped, %llu failed\n",
                         (unsigned long long) calls, (unsigned long long) rows, rows ? 100.0 * (double) top1_same / (double) rows : 0.0, rows ? sum_rel_h / (double) rows : 0.0,
                         max_rel_h, rows ? sum_rel_logit / (double) rows : 0.0, (unsigned long long) skipped, (unsigned long long) failed);
        }
        if (log) {
            std::fclose(log);
        }
    }
};
mtp_shadow_state gm;
}  // namespace

bool fle_basalt_mtp_shadow_on() {
    static const bool on = mode() == 2 && env_is("FLE_BASALT_MTP", "schatten");
    return on;
}

namespace {
void mtp_shadow_post(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res) {
    const fle_basalt_api * api = fle_basalt_get();
    if (g.bctx == nullptr || api == nullptr || api->mtp_init == nullptr || api->mtp_shadow_step == nullptr) {
        return;
    }
    auto * hy = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
    if (lctx.model.arch != LLM_ARCH_QWEN4EXP || hy == nullptr || !hy->get_mem_recr()->is_empty()) {
        return;   // only the MTP draft context (qwen4exp memory without a recurrent layer)
    }
    if (!gm.tried) {
        gm.tried = true;
        const auto & tmap = llama_internal_get_tensor_map(&lctx.model);
        for (const auto & kv : tmap) {
            const ggml_tensor * t = kv.second;
            if (t == nullptr || t->data == nullptr || t->buffer == nullptr || t->extra != nullptr) {
                continue;
            }
            if (ggml_backend_buffer_is_host(t->buffer) && kv.first != "token_embd.weight") {
                continue;
            }
            fle_basalt_tensor f{};
            f.name = kv.first.c_str();
            f.data = t->data;
            f.type = (int32_t) t->type;
            for (int k = 0; k < 4; ++k) {
                f.ne[k] = t->ne[k];
            }
            f.nbytes = ggml_nbytes(t);
            gm.tv.push_back(f);
        }
        fle_basalt_model_ptrs mp{};
        mp.tensors = gm.tv.data();
        mp.n_tensors = (int64_t) gm.tv.size();
        const int rc = api->mtp_init(g.bctx, &mp);
        if (rc != FLE_BASALT_OK) {
            std::fprintf(stderr, "fle-basalt mtp: draft layer not built (%d): %s; MTP shadow off\n", rc, api->last_error ? api->last_error() : "?");
            return;
        }
        if (const char * p = std::getenv("FLE_BASALT_MTP_LOG")) {
            gm.log = std::fopen(p, "w");
            if (gm.log) {
                std::fprintf(gm.log, "# call\trow\tpos\ttoken\tfle_top1\tbas_top1\tsame\trel_logit\trel_h\n");
            }
        }
        gm.ready = true;
        std::fprintf(stderr, "fle-basalt mtp: draft layer built from %zu tensors of the draft model; MTP shadow on\n", gm.tv.size());
    }
    if (!gm.ready) {
        return;
    }
    ++gm.calls;
    const int T = (int) ubatch.n_tokens;
    ggml_tensor * tl = res != nullptr ? res->get_logits() : nullptr;
    ggml_tensor * th = res != nullptr ? res->get_h_nextn() : nullptr;
    ggml_tensor * hin = res != nullptr ? ggml_graph_get_tensor(res->get_gf(), "fle_mtp_h_in") : nullptr;
    if (T < 1 || T > 8 || ubatch.token == nullptr || ubatch.pos == nullptr || ubatch.n_seqs != 1 || tl == nullptr || th == nullptr || hin == nullptr ||
        hin->ne[0] != 8192 || tl->ne[0] != kVocab) {
        ++gm.skipped;
        return;
    }
    const auto * lk = find_layer(hy->get_mem_attn(), 40);
    const auto * li = hy->get_mem_idx() ? find_layer(hy->get_mem_idx(), 40) : nullptr;
    if (lk == nullptr || li == nullptr || lk->k->type != GGML_TYPE_Q8_0 || lk->v->type != GGML_TYPE_Q8_0 || li->k->type != GGML_TYPE_Q8_0) {
        ++gm.skipped;
        return;
    }
    // cell = position for every row (the shadow reads the draft cells 0..pos)
    {
        const llama_kv_cells & ck = hy->get_mem_attn()->v_cells[0];
        for (int t = 0; t < T; ++t) {
            const llama_pos p = ubatch.pos[t];
            if (ck.is_empty((uint32_t) p) || ck.pos_get((uint32_t) p) != p) {
                ++gm.skipped;
                return;
            }
        }
    }
    ggml_backend_sched_synchronize(lctx.sched.get());
    const ggml_tensor * te = lctx.model.tok_embd;
    const auto * tr = te != nullptr ? ggml_get_type_traits(te->type) : nullptr;
    if (te == nullptr || te->data == nullptr || !ggml_backend_buffer_is_host(te->buffer) || tr == nullptr || tr->to_float == nullptr) {
        ++gm.skipped;
        return;
    }
    gm.embd.resize((size_t) T * kEmbd);
    for (int t = 0; t < T; ++t) {
        tr->to_float((const char *) te->data + (size_t) ubatch.token[t] * te->nb[1], gm.embd.data() + (size_t) t * kEmbd, kEmbd);
    }
    std::vector<int32_t> pos(T);
    std::vector<const float *> hr(T);
    for (int t = 0; t < T; ++t) {
        pos[t] = (int32_t) ubatch.pos[t];
        hr[t] = (const float *) ((const char *) hin->data + (size_t) t * hin->nb[1]);
    }
    fle_basalt_mtp_shadow_args a{};
    a.n_rows = T;
    a.pos = pos.data();
    a.embd = gm.embd.data();
    a.h_rows = hr.data();
    a.cells.k[0] = lk->k->data;
    a.cells.v[0] = lk->v->data;
    a.cells.idx[0] = li->k->data;
    a.cells.kv_row_bytes = (int64_t) lk->k->nb[1];
    a.cells.idx_row_bytes = (int64_t) li->k->nb[1];
    a.cells.rot = (lk->k_rot != nullptr ? 1 : 0) | (lk->v_rot != nullptr ? 2 : 0);
    gm.bas_logits.resize((size_t) T * kVocab);
    gm.bas_h.resize((size_t) T * 8192);
    a.logits = gm.bas_logits.data();
    a.h_out = gm.bas_h.data();
    const int rc = api->mtp_shadow_step(g.bctx, &a);
    if (rc != FLE_BASALT_OK) {
        if (++gm.failed <= 4) {
            std::fprintf(stderr, "fle-basalt mtp: shadow step failed (%d): %s\n", rc, api->last_error ? api->last_error() : "?");
        }
        return;
    }
    // FLE's outputs: logits rows for the output rows (in order), h_nextn for all rows (or only the outputs when masked)
    const int n_out = (int) tl->ne[1];
    gm.fle_logits.resize((size_t) n_out * kVocab);
    ggml_backend_tensor_get(tl, gm.fle_logits.data(), 0, gm.fle_logits.size() * sizeof(float));
    const int n_h = (int) th->ne[1];
    gm.fle_h.resize((size_t) n_h * 8192);
    ggml_backend_tensor_get(th, gm.fle_h.data(), 0, gm.fle_h.size() * sizeof(float));
    int j = 0;
    for (int t = 0; t < T; ++t) {
        if (ubatch.output != nullptr && ubatch.output[t] == 0) {
            continue;
        }
        if (j >= n_out) {
            break;
        }
        const float * f = gm.fle_logits.data() + (size_t) j * kVocab;
        const float * b = gm.bas_logits.data() + (size_t) t * kVocab;
        int af = -1, ab = -1;
        double dmax = 0, fmax = 0;
        for (int v = 0; v < kVocab; ++v) {
            if (!std::isfinite(f[v])) {
                continue;   // outside FLE's draft shortlist
            }
            if (af < 0 || f[v] > f[af]) af = v;
            if (ab < 0 || b[v] > b[ab]) ab = v;
            dmax = std::max(dmax, (double) std::fabs(b[v] - f[v]));
            fmax = std::max(fmax, (double) std::fabs(f[v]));
        }
        const int hrow = n_h == T ? t : j;
        double d2 = 0, r2 = 0;
        for (int k = 0; k < 8192; ++k) {
            const double fv = gm.fle_h[(size_t) hrow * 8192 + k], bv = gm.bas_h[(size_t) t * 8192 + k];
            d2 += (bv - fv) * (bv - fv);
            r2 += fv * fv;
        }
        const double rel_h = std::sqrt(d2 / std::max(r2, 1e-30)), rel_l = dmax / std::max(fmax, 1e-30);
        ++gm.rows;
        gm.top1_same += af == ab;
        gm.sum_rel_h += rel_h;
        gm.max_rel_h = std::max(gm.max_rel_h, rel_h);
        gm.sum_rel_logit += rel_l;
        if (gm.log) {
            std::fprintf(gm.log, "%llu\t%d\t%d\t%d\t%d\t%d\t%d\t%.4e\t%.4e\n", (unsigned long long) gm.calls, t, pos[t], ubatch.token[t], af, ab, af == ab ? 1 : 0, rel_l, rel_h);
        }
        ++j;
    }
}
}  // namespace

// ---------------------------------------------------------------------------------------------------------------- V2c (Marble): the draft rows on Basalt's kernels
// FLE_BASALT_MTP=1 (with FLE_BASALT=1 and -ctkd q8_0 -ctvd q8_0): the draft context's decode ubatches of sequence 0 run on Basalt's kernels instead of graph_compute, with FLE's
// memory bookkeeping untouched (the ubatch is applied, the graph built and its inputs set as always): the catch-up after a target window (no outputs, <= 8 rows:
// fle_basalt_mtp_catchup writes K/V and indexer rows) and the draft steps (1 row with output: fle_basalt_mtp_step writes the logits row and h_nextn into the graph's output
// tensors).  Anything else (prompt chunks, images, other sequences) and any failure goes to FLE's graph; then the next Basalt call rebuilds the layer's indexer state.
namespace {
struct mtp_v2c_state {
    bool layer_ok = false, vocab_ok = false, off = false;
    bool pending = false, dirty = true;
    int mode = 0;                                   // 1 catch-up, 2 step
    std::vector<fle_basalt_tensor> tv;
    std::vector<float> embd;
    std::vector<uint8_t> embd_gleich;               // FLE_BASALT_MTP_ROWS, per token: 0 not looked at, 1 the target's and the draft file's embedding rows are the same bytes, 2 not
    uint64_t n_rows_target = 0;                     // prompt rows whose embedding rows came from the target's buffer
    // V2c-B: the chain FLE's draft asked for (one draft step), and the one Basalt computed
    const void * chain_ctx = nullptr;
    int32_t chain_req = 0, chain_n = 0;
    int32_t chain_tok[8] = {};
    float    wurf_inv_td = 0.0f, chain_feat[40] = {};   // FLE_WURF
    uint64_t wurf_seed = 0, wurf_n = 0;
    int32_t (*chain_weiter)(const float *, int32_t) = nullptr;
    int32_t  chain_got = 0;
    std::vector<int32_t> kontext;   // tokens waiting for the shortlist
    uint64_t n_chain_rows = 0;
    uint64_t n_chain_req = 0, n_chain_ran = 0, n_chain_used = 0;
    // FLE 2.1 D1-S1: the context whose last ubatch was a draft step Basalt computed (its graph did not run: no "fle_mtp_argmax" node result)
    const void * step_ctx = nullptr;
    uint64_t n_catchup = 0, n_step = 0, n_graph = 0, n_failed = 0, n_rebuild_req = 0;
    double ms_catchup = 0, ms_step = 0;
    uint64_t n_prompt = 0, n_prompt_rows = 0;   // prefill: draft-context prompt ubatches on the library's prompt chain (mode 3)
    double ms_prompt = 0;
    // check mode (FLE_BASALT_MTP=pruef): Basalt's step output, compared with FLE's after the graph
    std::vector<float> p_logits, p_h, f_logits, f_h;
    bool p_pending = false;
    int32_t p_pos = -1, p_tok = -1;
    uint64_t p_rows = 0, p_top1 = 0;
    double p_sum_rel_h = 0, p_max_rel_h = 0, p_sum_rel_l = 0;
    FILE * p_log = nullptr;
    ~mtp_v2c_state() {
        if (p_rows > 0) {
            std::fprintf(stderr, "fle-basalt mtp check summary (V2c pruef): %llu draft steps compared, top-1 same %.2f %%, h_nextn rel. L2 mean %.3e max %.3e, "
                         "logits max |diff| / max |logit| mean %.3e\n", (unsigned long long) p_rows, 100.0 * (double) p_top1 / (double) p_rows,
                         p_sum_rel_h / (double) p_rows, p_max_rel_h, p_sum_rel_l / (double) p_rows);
        }
        if (p_log) {
            std::fclose(p_log);
        }
        if (n_catchup + n_step + n_failed > 0) {
            std::fprintf(stderr, "fle-basalt mtp summary (V2c): %llu catch-ups (mean %.3f ms), %llu draft steps (mean %.3f ms) on Basalt; %llu draft ubatches on FLE's graph "
                         "(prompt, images, other shapes), %llu failed (then FLE's graph), %llu indexer rebuilds requested; chains: %llu asked, %llu computed, %llu taken\n",
                         (unsigned long long) n_catchup, n_catchup ? ms_catchup / (double) n_catchup : 0.0, (unsigned long long) n_step,
                         n_step ? ms_step / (double) n_step : 0.0, (unsigned long long) n_graph, (unsigned long long) n_failed, (unsigned long long) n_rebuild_req,
                         (unsigned long long) n_chain_req, (unsigned long long) n_chain_ran, (unsigned long long) n_chain_used);
        }
        if (n_prompt > 0) {
            std::fprintf(stderr, "fle-basalt mtp summary (prefill): %llu draft prompt ubatches on the prompt chain (%llu rows, %llu with the target's embedding rows), %.1f ms in all, %.0f rows/s\n",
                         (unsigned long long) n_prompt, (unsigned long long) n_prompt_rows, (unsigned long long) n_rows_target, ms_prompt,
                         ms_prompt > 0 ? (double) n_prompt_rows / ms_prompt * 1000.0 : 0.0);
        }
    }
};
mtp_v2c_state gv;

bool mtp_pruef() {
    static const bool on = mode() == 2 && env_is("FLE_BASALT_MTP", "pruef");
    return on;
}

bool mtp_pre(llama_context & lctx, const llama_ubatch & ubatch) {
    gv.pending = false;
    gv.step_ctx = nullptr;
    auto * hy = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
    if (lctx.model.arch != LLM_ARCH_QWEN4EXP || hy == nullptr || !hy->get_mem_recr()->is_empty()) {
        return false;   // not the MTP draft context
    }
    const fle_basalt_api * api = fle_basalt_get();
    const int T = (int) ubatch.n_tokens;
    int n_out = 0;
    bool ok = !gv.off && g.bctx != nullptr && api != nullptr && api->mtp_init != nullptr && api->mtp_vocab != nullptr && api->mtp_catchup != nullptr &&
              api->mtp_step != nullptr && T >= 1 && (T <= 8 || (prompt_s1b() && api->mtp_prompt != nullptr)) && ubatch.n_seqs == 1 && ubatch.token != nullptr &&
              ubatch.pos != nullptr && ubatch.seq_id != nullptr && ubatch.n_seq_id != nullptr;
    for (int t = 0; ok && t < T; ++t) {
        ok = ubatch.n_seq_id[t] == 1 && ubatch.seq_id[t][0] == 0 && ubatch.pos[t] == ubatch.pos[0] + t;
        n_out += ubatch.output != nullptr && ubatch.output[t] != 0;
    }
    // mode 3 (FLE_BASALT_PROMPT=2): a prompt ubatch of the draft context (more than 8 rows, no outputs) on the library's prompt chain
    static const bool mtp_prompt_on = !env_is("FLE_BASALT_MTP_PROMPT", "0");   // FLE_BASALT_MTP_PROMPT=0: draft prompt ubatches stay on FLE's graph
    gv.mode = !ok ? 0 : (T > 8 ? (n_out == 0 && mtp_prompt_on ? 3 : 0) : n_out == 0 ? 1 : (T == 1 && n_out == 1) ? 2 : 0);
    const bool step_shape = gv.mode == 2;   // a draft step left to FLE's graph writes only cells the next catch-up writes again, and no indexer state of Basalt
    // a draft step whose token the graph samples itself (backend sampling, --spec-draft-backend-sampling, FLE's default): its outputs are the sampler's tensors, which only
    // the graph fills (and FLE then reads no logits row): FLE's graph.  V2c steps need --no-spec-draft-backend-sampling (the draft takes FLE's argmax over the logits row)
    if (gv.mode == 2 && lctx.sampling.samplers.find(0) != lctx.sampling.samplers.end()) {
        static bool told = false;
        if (!told && !mtp_pruef()) {
            told = true;
            std::fprintf(stderr, "fle-basalt mtp: the draft samples on the backend (--spec-draft-backend-sampling): draft steps stay on FLE's graph, only the catch-up on Basalt; "
                                 "for Basalt's draft steps start with --no-spec-draft-backend-sampling\n");
        }
        if (!mtp_pruef()) {
            gv.mode = 0;
        }
    }
    // diagnosis: FLE_BASALT_MTP_NACHHOLEN=0 leaves the catch-up to FLE's graph, FLE_BASALT_MTP_SCHRITT=0 the draft steps
    static const bool nach_on = !env_is("FLE_BASALT_MTP_NACHHOLEN", "0"), schritt_on = !env_is("FLE_BASALT_MTP_SCHRITT", "0");
    if ((gv.mode == 1 && !nach_on) || (gv.mode == 2 && !schritt_on)) {
        gv.mode = 0;
    }
    if (gv.mode == 0) {
        ++gv.n_graph;
        if (!step_shape) {
            gv.dirty = true;   // FLE's graph writes draft cells (prompt, other shapes): Basalt rebuilds its indexer state next time
        }
        return false;
    }
    gv.pending = true;
    return true;
}

bool mtp_init_once(llama_context & lctx, const fle_basalt_api * api) {
    if (!gv.layer_ok) {
        const auto & tmap = llama_internal_get_tensor_map(&lctx.model);
        gv.tv.clear();
        for (const auto & kv : tmap) {
            const ggml_tensor * t = kv.second;
            if (t == nullptr || t->data == nullptr || t->buffer == nullptr || t->extra != nullptr) {
                continue;
            }
            if (ggml_backend_buffer_is_host(t->buffer) && kv.first != "token_embd.weight" && kv.first != "output.weight") {   // output.weight on the host: only with the shortlist
                continue;
            }
            fle_basalt_tensor f{};
            f.name = kv.first.c_str();
            f.data = t->data;
            f.type = (int32_t) t->type;
            for (int k = 0; k < 4; ++k) {
                f.ne[k] = t->ne[k];
            }
            f.nbytes = ggml_nbytes(t);
            gv.tv.push_back(f);
        }
        fle_basalt_model_ptrs mp{};
        mp.tensors = gv.tv.data();
        mp.n_tensors = (int64_t) gv.tv.size();
        const int rc = api->mtp_init(g.bctx, &mp);
        if (rc != FLE_BASALT_OK) {
            std::fprintf(stderr, "fle-basalt mtp: draft layer not built (%d): %s; V2c off, FLE's draft graph as before\n", rc, api->last_error ? api->last_error() : "?");
            gv.off = true;
            return false;
        }
        gv.layer_ok = true;
    }
    if (!gv.vocab_ok) {
        const void * w = nullptr;
        const int32_t * ids = nullptr;
        int64_t n = 0;
        int w_type = GGML_TYPE_Q8_0;
        const bool sub = fle_mtp_vocab_device(&w, &ids, &n, &w_type);
        const int rc = api->mtp_vocab(g.bctx, sub ? w : nullptr, sub ? ids : nullptr, sub ? (int32_t) n : 0, w_type);
        if (rc != FLE_BASALT_OK) {
            return false;   // no main arena yet: try again at the next draft ubatch
        }
        gv.vocab_ok = true;
        std::fprintf(stderr, "fle-basalt mtp: draft layer built from %zu tensors of the draft model, head %s; V2c on (catch-up and draft steps on Basalt's kernels)\n",
                     gv.tv.size(), sub ? "shortlist in place" : "full vocabulary");
    }
    return true;
}

// FLE_BASALT_MTP_ROWS (default 1): the embedding rows of a draft prompt ubatch in the target's page-locked buffer, which holds them since the target's ubatch before it; nullptr:
// other tokens, or the two files differ in one of their rows
const float * mtp_embd_target(const llama_model & dft, const llama_ubatch & ubatch, int T) {
    static const bool on = !env_is("FLE_BASALT_MTP_ROWS", "0");
    if (!on || T <= 8 || g.pin_buf == nullptr || g.pin_pos0 < 0 || g.model_key == nullptr) {
        return nullptr;
    }
    const int64_t o = ubatch.pos[0] - g.pin_pos0;
    if (o < 0 || o + T > (int64_t) g.pin_tok.size() || std::memcmp(g.pin_tok.data() + o, ubatch.token, (size_t) T * sizeof(int32_t)) != 0) {
        return nullptr;
    }
    const ggml_tensor * a = g.model_key->tok_embd;
    const ggml_tensor * b = dft.tok_embd;
    if (a == nullptr || a->data == nullptr || a->type != b->type || a->ne[0] != b->ne[0] || a->ne[1] != b->ne[1] || !ggml_backend_buffer_is_host(a->buffer)) {
        return nullptr;
    }
    const size_t bytes = ggml_row_size(a->type, a->ne[0]);
    gv.embd_gleich.resize((size_t) a->ne[1], 0);
    for (int t = 0; t < T; ++t) {
        const size_t id = (size_t) ubatch.token[t];
        uint8_t & s = gv.embd_gleich[id];
        if (s == 0) {
            s = std::memcmp((const char *) a->data + id * a->nb[1], (const char *) b->data + id * b->nb[1], bytes) == 0 ? 1 : 2;
        }
        if (s != 1) {
            return nullptr;
        }
    }
    gv.n_rows_target += (uint64_t) T;
    return (const float *) ((const char *) ggml_backend_buffer_get_base(g.pin_buf) + (size_t) o * pin_row_bytes());   // (BF16 rows with FLE_BASALT_ROWS_BF16)
}

// FLE_BASALT_FRUEH: the chain asks after every draft whether to go on; the card already computes the inputs of the next row, which covers filling the window's rows known so far
int32_t frueh_weiter(const float * feat, int32_t k) {
    const int32_t r = gv.chain_weiter(feat, k);
    if (fr.da && k >= 1 && k <= 7) {
        const int32_t * t = (const int32_t *) feat - 16;   // the drafts (fle_basalt.h)
        for (int32_t i = 0; i < k; ++i) {
            fr.text[fr.req.n_vor + 1 + i] = t[i];
        }
        if (llama_fle_ple_kalt()) {   // rows that may come from the disk: announced now, read at the end.  frueh_fenster runs before common/speculative.cpp announces the drafts
            frueh_ansagen(fr.n_angesagt, k + 1);
            fr.n_angesagt = std::max(fr.n_angesagt, k + 1);
            return r;
        }
        if (!frueh_zeilen(k + 1)) {
            fr.da = false;
        } else if (fr.ms_zeilen > 0.1) {   // rows from the disk: announce from the next draft on, not only from the next window on
            fle_ple_fenster_zeit(fr.ms_zeilen, k + 1);
        }
    }
    return r;
}

// the chain has ended: the drafts FLE will take, their window, and behind it the draft layer.  dft: the draft context, ra: what its chain was called with
void frueh_fenster(const llama_context & dft, const fle_basalt_mtp_rows_args & ra) {
    fr.da = false;
    int32_t neu[8] = {};
    const auto & q = fr.req;
    const int32_t n = q.plan(q.user, gv.chain_tok, gv.chain_feat, gv.chain_n, neu);
    auto * zc = (llama_context *) const_cast<void *>(g.ctx_key);
    const ggml_tensor * hd = zc->h_nextn_dev;
    if (n < 1 || n + 1 > std::min(8, g.max_win) || !zc->cparams.embeddings_nextn_dev || hd == nullptr || hd->data == nullptr || hd->type != GGML_TYPE_F32 || hd->ne[0] != 8192 ||
        hd->ne[1] < n + 1) {
        return;
    }
    const int T = n + 1;
    int gleich = 1;   // row 0 is the sampled token
    while (gleich < std::min(T, fr.n_zeilen) && fr.text[q.n_vor + gleich] == neu[gleich - 1]) {
        ++gleich;
    }
    fr.n_zeilen = std::min(fr.n_zeilen, gleich);
    int bekannt = 1;   // announced rows the window really takes
    while (bekannt < std::min(T, fr.n_angesagt) && fr.text[q.n_vor + bekannt] == neu[bekannt - 1]) {
        ++bekannt;
    }
    std::copy(neu, neu + n, fr.text + q.n_vor + 1);
    frueh_ansagen(std::max(bekannt, fr.n_zeilen), T);   // the last draft of a full chain (the library does not ask after it), and drafts copied from the context
    if (!frueh_zeilen(T)) {
        return;
    }
    if (fr.ms_zeilen > 0.02 + 0.01 * T) {   // rows from the disk: announce the next ones (replace_run_basalt finds these in RAM and would not notice)
        fle_ple_fenster_zeit(fr.ms_zeilen, T);
    }
    const fle_basalt_api * api = fle_basalt_get();
    fle_basalt_window_step_args a{};
    a.pos = (int32_t) g.own_pos;
    a.n_rows = T;
    a.n_vocab = kVocab;
    a.embd = fr.embd.data();
    a.ple_embd = fr.ple.data();
    for (int i = 0; i < T; ++i) {
        a.h_rows[0][i] = (float *) ((char *) hd->data + (size_t) i * hd->nb[1]);   // the batch of one sequence: row i of the window is row i of the batch
    }
    a.n_cand = fr.n_cand;
    a.kopf = fr.kopf;
    a.frueh = 1;
    int rc = api->window_run(g.bctx, &a);
    if (rc != FLE_BASALT_OK) {   // NOT_IMPL: this row count runs plain or is not captured yet; anything else shows at FLE's own call
        if (rc != FLE_BASALT_E_NOT_IMPL && ++fr.n_fehler <= 3) {
            std::fprintf(stderr, "fle-basalt: FLE_BASALT_FRUEH: launch failed (%d): %s\n", rc, api->last_error ? api->last_error() : "?");
        }
        return;
    }
    if ((frueh_bits() & 2) == 0 || q.art == 0 || q.h0 == nullptr) {
        return;
    }
#if defined(__linux__)
    if (!fr.gesucht) {
        fr.gesucht = true;
        fr.vorgriff = (fle_basalt_vorgriff_t) dlsym(api->handle, "fle_basalt_vorgriff");
    }
#endif
    const ggml_tensor * te = dft.model.tok_embd;
    const auto * tr = te != nullptr ? ggml_get_type_traits(te->type) : nullptr;
    if (fr.vorgriff == nullptr || tr == nullptr || tr->to_float == nullptr) {
        return;
    }
    for (int i = 0; i < T; ++i) {
        tr->to_float((const char *) te->data + (size_t) fr.text[q.n_vor + i] * te->nb[1], fr.embd_dft.data() + (size_t) i * kEmbd, kEmbd);
    }
    fle_basalt_vorgriff_args v{};
    v.n_rows = T;
    v.pos = a.pos;
    v.tokens = fr.text + q.n_vor;
    v.embd = fr.embd_dft.data();
    v.h0 = q.h0;
    v.h_rows = a.h_rows[0][0];
    v.cells = ra.cells;
    v.art = q.art;
    v.top_k = q.top_k;
    v.top_p = q.top_p;
    v.temp = q.temp;
    v.seed = q.seed;
    v.n = q.n;
    rc = fr.vorgriff(g.bctx, &v);
    if (rc != FLE_BASALT_OK && rc != FLE_BASALT_E_NOT_IMPL && ++fr.n_fehler <= 3) {
        std::fprintf(stderr, "fle-basalt: FLE_BASALT_FRUEH: draw ahead failed (%d): %s\n", rc, api->last_error ? api->last_error() : "?");
    }
}

bool mtp_run(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res) {
    if (!gv.pending) {
        return false;
    }
    gv.pending = false;
    const double t0 = now_ms();
    const fle_basalt_api * api = fle_basalt_get();
    auto * hy = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
    const int T = (int) ubatch.n_tokens;
    auto to_graph = [&](const char * why) {
        if (why != nullptr && ++gv.n_failed <= 4) {
            std::fprintf(stderr, "fle-basalt mtp: %s; FLE's graph computes this draft ubatch\n", why);
        }
        gv.dirty = true;
        return false;
    };
    try {
        if (api == nullptr || hy == nullptr || !mtp_init_once(lctx, api)) {
            ++gv.n_graph;
            gv.dirty = true;
            return false;
        }
        ggml_tensor * hin = res != nullptr ? ggml_graph_get_tensor(res->get_gf(), "fle_mtp_h_in") : nullptr;
        // on the device (catch-up: rows from h_nextn_dev) or in FLE's pinned host compute buffer (draft steps): the library copies them with cudaMemcpyDefault
        if (hin == nullptr || hin->type != GGML_TYPE_F32 || hin->ne[0] != 8192 || hin->buffer == nullptr || hin->data == nullptr) {
            return to_graph("the draft graph's input h rows (fle_mtp_h_in) are missing");
        }
        const auto * lk = find_layer(hy->get_mem_attn(), 40);
        const auto * li = hy->get_mem_idx() ? find_layer(hy->get_mem_idx(), 40) : nullptr;
        if (lk == nullptr || li == nullptr || lk->k->type != GGML_TYPE_Q8_0 || lk->v->type != GGML_TYPE_Q8_0 || li->k->type != GGML_TYPE_Q8_0) {
            gv.off = true;
            return to_graph("the draft cells are not q8_0 (-ctkd q8_0 -ctvd q8_0); V2c off");
        }
        {
            const llama_kv_cells & ck = hy->get_mem_attn()->v_cells[0];
            for (int t = 0; t < T; ++t) {
                const llama_pos p = ubatch.pos[t];
                if (ck.is_empty((uint32_t) p) || ck.pos_get((uint32_t) p) != p || !ck.seq_has((uint32_t) p, 0)) {
                    return to_graph("a draft row's cell is not its position");
                }
            }
        }
        const ggml_tensor * te = lctx.model.tok_embd;
        const auto * tr = te != nullptr ? ggml_get_type_traits(te->type) : nullptr;
        if (te == nullptr || te->data == nullptr || !ggml_backend_buffer_is_host(te->buffer) || tr == nullptr || tr->to_float == nullptr) {
            gv.off = true;
            return to_graph("the draft token_embd is not on the host; V2c off");
        }
        const float * embd_rows = mtp_embd_target(lctx.model, ubatch, T);
        const bool vom_ziel = embd_rows != nullptr;
        if (embd_rows == nullptr) {
            gv.embd.resize((size_t) T * kEmbd);
            auto teil = [&](int a, int b) {
                for (int t = a; t < b; ++t) {
                    tr->to_float((const char *) te->data + (size_t) ubatch.token[t] * te->nb[1], gv.embd.data() + (size_t) t * kEmbd, kEmbd);
                }
            };
            const int nt = std::max(1, std::min(8, T / 256));
            std::vector<std::thread> th;
            for (int w = 1; w < nt; ++w) {
                th.emplace_back(teil, (int) ((int64_t) T * w / nt), (int) ((int64_t) T * (w + 1) / nt));
            }
            teil(0, T / nt);
            for (auto & x : th) {
                x.join();
            }
            embd_rows = gv.embd.data();
        }
        std::vector<int32_t> pos_v((size_t) T);
        std::vector<const float *> hr_v((size_t) T);
        int32_t * pos = pos_v.data();
        const float ** hr = hr_v.data();
        // the h rows: with state rows (the catch-up after a target window, rows of the target's h_nextn device buffer) fle_mtp_h_in is a get_rows node that only the
        // skipped graph would fill: read the source rows themselves; else (draft steps, rows from the host) the graph input fle_mtp_h_in, set by set_inputs
        llama_context * hsrc = nullptr;
        const bool state_rows = ubatch.data != nullptr && !ubatch.data->embd_state_row.empty();
        if (state_rows) {
            hsrc = lctx.cparams.ctx_state_src;
            const ggml_tensor * hs = hsrc != nullptr ? hsrc->get_h_nextn_dev() : nullptr;
            if (hs == nullptr || hs->type != GGML_TYPE_F32 || hs->ne[0] != 8192 || hs->data == nullptr || ubatch.data->embd_state_row.size() != (size_t) T) {
                return to_graph("the state rows' source (the target's h_nextn device buffer) is not usable");
            }
            for (int t = 0; t < T; ++t) {
                const int32_t r = ubatch.data->embd_state_row[(size_t) t];
                if (r < 0 || r >= hs->ne[1]) {
                    return to_graph("a state row is outside the target's h_nextn device buffer");
                }
                hr[t] = (const float *) ((const char *) hs->data + (size_t) r * hs->nb[1]);
            }
        }
        for (int t = 0; t < T; ++t) {
            pos[t] = (int32_t) ubatch.pos[t];
            if (!state_rows) {
                hr[t] = (const float *) ((const char *) hin->data + (size_t) t * hin->nb[1]);
            }
        }
        fle_basalt_mtp_rows_args a{};
        a.n_rows = T;
        a.rebuild = gv.dirty ? 1 : 0;
        a.pos = pos;
        a.embd = embd_rows;
        static const bool embd_da = !env_is("FLE_BASALT_MTP_EMBD", "0") && api->caps != nullptr && (api->caps() & FLE_BASALT_CAPS_EMBD_ID) != 0;
        a.embd_id = vom_ziel && embd_da ? g.pin_id : 0;   // the target's chain has just used these rows: they are still on the device
        a.embd_type = vom_ziel && rows_bf16_on() ? 1 : 0;
        a.h_rows = hr;
        a.cells.k[0] = lk->k->data;
        a.cells.v[0] = lk->v->data;
        a.cells.idx[0] = li->k->data;
        a.cells.kv_row_bytes = (int64_t) lk->k->nb[1];
        a.cells.idx_row_bytes = (int64_t) li->k->nb[1];
        a.cells.rot = (lk->k_rot != nullptr ? 1 : 0) | (lk->v_rot != nullptr ? 2 : 0);
        if (gv.mode == 2) {
            a.token_p1 = (int32_t) ubatch.token[0] + 1;
            ggml_tensor * tl = res->get_logits();
            ggml_tensor * th = res->get_h_nextn();
            if (tl == nullptr || th == nullptr || tl->type != GGML_TYPE_F32 || th->type != GGML_TYPE_F32 || tl->ne[0] != kVocab || ggml_nelements(tl) != kVocab ||
                ggml_nelements(th) != 8192 || !ggml_is_contiguous(tl) || !ggml_is_contiguous(th) || tl->buffer == nullptr || th->buffer == nullptr ||
                tl->data == nullptr || th->data == nullptr) {
                return to_graph("the draft graph's logits / h_nextn outputs are not one contiguous row each");
            }
            a.logits_dev = (float *) tl->data;
            a.logits_stride = kVocab;
            a.h_dev = (float *) th->data;
            if (mtp_pruef()) {   // check mode: Basalt's row into host buffers, FLE's graph computes the ubatch afterwards, the post-hook compares
                gv.p_logits.resize((size_t) kVocab);
                gv.p_h.resize(8192);
                a.logits_dev = gv.p_logits.data();
                a.h_dev = gv.p_h.data();
            } else if (gv.chain_req > 1 && gv.chain_ctx == &lctx) {   // V2c-B: the rest of the greedy chain in the same call
                a.n_chain = gv.chain_req;
                a.chain_tokens = gv.chain_tok;
                a.wurf_inv_td = gv.wurf_inv_td; a.wurf_seed = gv.wurf_seed; a.wurf_n = gv.wurf_n; a.chain_feat = gv.chain_feat;
                gv.chain_got = gv.chain_req; a.chain_weiter = gv.chain_weiter; a.chain_got = &gv.chain_got;
                if (fr.da && a.chain_weiter != nullptr) { a.chain_weiter = frueh_weiter; }
                std::fill(gv.chain_tok, gv.chain_tok + 8, -1);
            }
        }
        gv.chain_req = 0;   // one draft step
        gv.chain_n = 0;
        ggml_backend_sched_synchronize(lctx.sched.get());   // set_inputs copied the h rows (possibly async on FLE's stream)
        if (hsrc != nullptr) {
            ggml_backend_sched_synchronize(hsrc->sched.get());   // the pending row was written into the target's buffer (llama_set_embeddings_nextn_rows)
        }
        gv.n_rebuild_req += a.rebuild;
        if (gv.mode == 2 && !gv.kontext.empty()) {
            if (api->mtp_vocab_add != nullptr) { api->mtp_vocab_add(g.bctx, gv.kontext.data(), (int32_t) gv.kontext.size()); }
            gv.kontext.clear();
        }
        const int rc = gv.mode == 3 ? api->mtp_prompt(g.bctx, &a) : gv.mode == 1 ? api->mtp_catchup(g.bctx, &a) : api->mtp_step(g.bctx, &a);
        if (rc == FLE_BASALT_E_NOT_IMPL && gv.mode == 3) {
            ++gv.n_graph;
            gv.dirty = true;
            return false;   // no prompt chain yet: FLE's graph
        }
        if (rc != FLE_BASALT_OK) {
            const std::string why = std::string(gv.mode == 1 ? "catch-up" : "draft step") + " failed (" + std::to_string(rc) + "): " + (api->last_error ? api->last_error() : "?");
            return to_graph(why.c_str());
        }
        gv.dirty = false;
        if (gv.mode == 3) {
            ++gv.n_prompt;
            gv.n_prompt_rows += (uint64_t) T;
            gv.ms_prompt += now_ms() - t0;
        } else if (gv.mode == 1) {
            ++gv.n_catchup;
            gv.ms_catchup += now_ms() - t0;
        } else {
            ++gv.n_step;
            gv.ms_step += now_ms() - t0;
            if (a.n_chain > 1 && gv.chain_got >= 1 && gv.chain_tok[gv.chain_got - 1] >= 0) {
                gv.chain_n = gv.chain_got;
                gv.n_chain_rows += (uint64_t) gv.chain_got;
                ++gv.n_chain_ran;
                if (fr.da && !mtp_pruef()) { frueh_fenster(lctx, a); }
            }
        }
        if (mtp_pruef()) {   // FLE's graph computes this ubatch as well (its cells and outputs win); a step is compared in the post-hook
            gv.p_pending = gv.mode == 2;
            gv.p_pos = pos[0];
            gv.p_tok = ubatch.token[0];
            return false;
        }
        if (gv.mode == 2) {
            gv.step_ctx = &lctx;
        }
        return true;
    } catch (const std::exception & e) {
        const std::string why = std::string("exception: ") + e.what();
        return to_graph(why.c_str());
    }
}

// check mode: FLE's graph has computed the draft step Basalt computed before it (with its own K/V and indexer writes, its own indexer state): compare the outputs
void mtp_pruef_post(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res) {
    if (!gv.p_pending) {
        return;
    }
    gv.p_pending = false;
    ggml_tensor * tl = res != nullptr ? res->get_logits() : nullptr;
    ggml_tensor * th = res != nullptr ? res->get_h_nextn() : nullptr;
    if (tl == nullptr || th == nullptr || ubatch.n_tokens != 1 || ubatch.pos[0] != gv.p_pos || ubatch.token == nullptr || ubatch.token[0] != gv.p_tok) {
        return;
    }
    ggml_backend_sched_synchronize(lctx.sched.get());
    gv.f_logits.resize((size_t) kVocab);
    gv.f_h.resize(8192);
    ggml_backend_tensor_get(tl, gv.f_logits.data(), 0, (size_t) kVocab * sizeof(float));
    ggml_backend_tensor_get(th, gv.f_h.data(), 0, 8192 * sizeof(float));
    const float * f = gv.f_logits.data();
    const float * b = gv.p_logits.data();
    int af = -1, ab = -1;
    double dmax = 0, fmax = 0;
    for (int v = 0; v < kVocab; ++v) {
        if (!std::isfinite(f[v])) {
            continue;
        }
        if (af < 0 || f[v] > f[af]) af = v;
        if (ab < 0 || b[v] > b[ab]) ab = v;
        dmax = std::max(dmax, (double) std::fabs(b[v] - f[v]));
        fmax = std::max(fmax, (double) std::fabs(f[v]));
    }
    double d2 = 0, r2 = 0;
    for (int k = 0; k < 8192; ++k) {
        const double fv = gv.f_h[(size_t) k], bv = gv.p_h[(size_t) k];
        d2 += (bv - fv) * (bv - fv);
        r2 += fv * fv;
    }
    const double rel_h = std::sqrt(d2 / std::max(r2, 1e-30)), rel_l = dmax / std::max(fmax, 1e-30);
    ++gv.p_rows;
    gv.p_top1 += af == ab;
    gv.p_sum_rel_h += rel_h;
    gv.p_max_rel_h = std::max(gv.p_max_rel_h, rel_h);
    gv.p_sum_rel_l += rel_l;
    if (gv.p_log == nullptr && gv.p_rows == 1) {
        if (const char * p = std::getenv("FLE_BASALT_MTP_LOG")) {
            gv.p_log = std::fopen(p, "w");
            if (gv.p_log) {
                std::fprintf(gv.p_log, "# call\trow\tpos\ttoken\tfle_top1\tbas_top1\tsame\trel_logit\trel_h\n");
            }
        }
    }
    if (gv.p_log) {
        std::fprintf(gv.p_log, "%llu\t0\t%d\t%d\t%d\t%d\t%d\t%.4e\t%.4e\n", (unsigned long long) gv.p_rows, gv.p_pos, gv.p_tok, af, ab, af == ab ? 1 : 0, rel_l, rel_h);
    }
}
}  // namespace

bool fle_basalt_mtp_on() {
    static const bool on = mode() == 2 && (env_is("FLE_BASALT_MTP", "1") || env_is("FLE_BASALT_MTP", "pruef"));
    return on;
}

bool fle_basalt_mtp_name_h() {
    return fle_basalt_mtp_shadow_on() || fle_basalt_mtp_on();
}

void fle_basalt_mtp_chain_request(const llama_context * ctx_dft, int32_t n) {
    static const bool on = fle_basalt_mtp_on() && env_is("FLE_BASALT_MTP_KETTE", "1");
    gv.chain_n = 0;
    fr.da = false;
    gv.chain_req = on && n > 1 && n <= 8 ? n : 0;
    gv.chain_ctx = ctx_dft;
    gv.n_chain_req += gv.chain_req > 0;
    gv.wurf_inv_td = 0.0f;
    gv.chain_weiter = nullptr;
}

void fle_basalt_mtp_chain_wurf(float inv_td, uint64_t seed, uint64_t n) {   // after chain_request: this chain draws with the target's noise
    gv.wurf_inv_td = inv_td; gv.wurf_seed = seed; gv.wurf_n = n;
}

void fle_basalt_mtp_chain_stopp(int32_t (*weiter)(const float *, int32_t)) { gv.chain_weiter = weiter; }

void fle_basalt_mtp_vocab_kontext(const int32_t * ids, int32_t n) { if (fle_basalt_mtp_on()) { gv.kontext.insert(gv.kontext.end(), ids, ids + n); } }

const float * fle_basalt_mtp_chain_feat() { return gv.chain_feat; }

bool fle_basalt_owns() { return g.own_pos >= 0; }   // the arena holds the target's state (else the next window is a hand-over: pending rows + window <= 8)

bool fle_basalt_mtp_chain_ready(const llama_context * ctx_dft) {
    return gv.chain_ctx == ctx_dft && gv.chain_n > 0;
}

bool fle_basalt_mtp_stepped(const llama_context * ctx_dft) {
    return gv.step_ctx == ctx_dft;
}

int32_t fle_basalt_mtp_chain_get(const llama_context * ctx_dft, int32_t * tokens, int32_t n_max) {
    const int32_t n = gv.chain_ctx == ctx_dft && gv.chain_n > 0 && gv.chain_n <= n_max ? gv.chain_n : 0;
    for (int32_t i = 0; i < n; ++i) {
        tokens[i] = gv.chain_tok[i];
    }
    gv.chain_n = 0;
    gv.chain_req = 0;
    gv.n_chain_used += n > 0;
    return n;
}

// ---------------------------------------------------------------------------------------------------------------- the end of a context
namespace {
// everything here that points into the context, its memory or its model.  The state Basalt holds goes with them: nothing is written back
void kontext_vergessen() {
    fle_basalt_prompt_next(nullptr, nullptr, -1);   // the row threads read the model
    fle_basalt_state_wait();
    g.own_pos = -1;
    g.own_mem = nullptr;
    g.win_n = 0;
    g.win_cut = -1;
    g.n_pre = 0;
    g.last_rs_pend = 0;
    g.pending = g.prompt = g.prompt_tail = g.prompt_all = false;
    g.cur = shadow_state::ub_rec{};
    g.prev = shadow_state::ub_rec{};
    g.sched = nullptr;
    g.model_key = nullptr;
    g.pin_tok.clear();
    g.pin_pos0 = -1;
    g.pin_id = 0;
    g.kand_ctx = nullptr;
    g.kand_n = 0;
    g.rows_ctx = nullptr;
    g.rows_dst = nullptr;
    gx.v.clear();
    gx.ctx = nullptr;
    gx.hy = nullptr;
    gx.prf_dst = nullptr;
    gx.warten = nullptr;
    gx.user = nullptr;
    fr.da = false;
    fr.n_cand = 0;
    gv.pending = gv.p_pending = false;
    gv.dirty = true;
    gv.step_ctx = gv.chain_ctx = nullptr;
    gv.chain_req = gv.chain_n = 0;
    gv.chain_weiter = nullptr;
    gv.kontext.clear();
    gv.embd_gleich.clear();
}
}  // namespace

void fle_basalt_context_gone(const llama_context * lctx) {
    if (lctx == nullptr) {
        return;
    }
    if (g.ctx_key != (const void *) lctx) {
        if (!g.inited && g.model_key == &lctx->model) {
            g.model_key = nullptr;
        }
        return;
    }
    static const char weg = 0;
    kontext_vergessen();
    g.ctx_key = &weg;   // the address of no context: a later one may lie where this one was
    gv.off = true;      // the library's draft layer reads the draft model's buffers
}

void fle_basalt_ende() {
    if (!g.inited || g.broken) {   // (broken: release_broken gave the memory back)
        return;
    }
    const fle_basalt_api * api = fle_basalt_get();
    kontext_vergessen();
    if (g.bctx != nullptr && api != nullptr && api->shutdown != nullptr) {
        if (api->shadow_stats) {   // the summary at the process's end shows the next instance only
            char sb[2048] = {0};
            api->shadow_stats(g.bctx, sb, sizeof(sb));
            std::fprintf(stderr, "  %s\n", sb);
        }
        const char * gpu_env = std::getenv("FLE_BASALT_GPU");
        const int gpu = gpu_env != nullptr ? std::atoi(gpu_env) : 0;
        uint64_t f0 = 0, f1 = 0, tot = 0;
        if (api->mem_info) api->mem_info(gpu, &f0, &tot);
        api->shutdown(g.bctx);   // waits for the device first
        if (api->mem_info) api->mem_info(gpu, &f1, &tot);
        std::fprintf(stderr, "fle-basalt: the model goes, %.1f MiB of Basalt's device memory given back; it starts anew with the next context\n", ((double) f1 - (double) f0) / 1048576.0);
    }
    g.bctx = nullptr;
    g.tensors.clear();
    g.mc = nullptr;   // FLE's MoE cache belongs to the context
    g.mc_ctl = nullptr;
    g.mc_layers = 0;
    g.mc_gen = 0;
    g.mc_names.clear();
    g.mc_host.clear();
    g.mc_msg.clear();
    if (g.mc_buf != nullptr) {
        ggml_backend_buffer_free(g.mc_buf);
        g.mc_buf = nullptr;
    }
    g.mh = nullptr;   // (never freed, idle without windows)
    if (g.log != nullptr) {
        std::fclose(g.log);
        g.log = nullptr;
    }
    g.prompt_chain_ok = g.prompt_chain_off = g.prompt_big_seen = false;
    g.pause = 0;
    gx.groesse = 0;
    gv.layer_ok = gv.vocab_ok = gv.off = false;
    gv.tv.clear();
    g.ctx_key = nullptr;
    g.inited = false;
}

void fle_basalt_shadow_post(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res) {
    if (fle_basalt_mtp_shadow_on() && &lctx != g.ctx_key) {   // V2b
        try {
            mtp_shadow_post(lctx, ubatch, res);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "fle-basalt mtp: exception in the shadow: %s\n", e.what());
            gm.ready = false;
        }
        return;
    }
    if (g.inited && &lctx != g.ctx_key) {   // V2c: the draft context (only the check mode looks at it after the graph)
        if (mtp_pruef()) {
            try {
                mtp_pruef_post(lctx, ubatch, res);
            } catch (const std::exception & e) {
                std::fprintf(stderr, "fle-basalt mtp: exception in the check: %s\n", e.what());
            }
        }
        return;
    }
    if (g.broken || !g.pending) {
        return;
    }
    g.pending = false;
    try {
        const double t0 = now_ms();
        const fle_basalt_api * api = fle_basalt_get();
        const llama_model & model = lctx.model;
        ggml_tensor * tl = res != nullptr ? res->get_logits() : nullptr;
        if (tl == nullptr) {
            return;   // this ubatch has no output row
        }
        if (tl->ne[0] != kVocab || tl->type != GGML_TYPE_F32) {
            fail_once("FLE's logits tensor is not F32 [248320]");
            return;
        }
        ggml_backend_sched_synchronize(lctx.sched.get());
        ggml_backend_tensor_get(tl, g.fle_logits.data(), 0, (size_t) kVocab * sizeof(float));

        // FLE's embedding row: the host token_embd table, dequantized as the graph's GET_ROWS does
        const int32_t tok = ubatch.token[0];
        {
            const ggml_tensor * te = model.tok_embd;
            if (te == nullptr || te->data == nullptr || te->ne[0] != kEmbd) {
                fail_once("token_embd not readable on the host");
                return;
            }
            const auto * tr = ggml_get_type_traits(te->type);
            if (tr == nullptr || tr->to_float == nullptr) {
                fail_once("token_embd type has no to_float");
                return;
            }
            tr->to_float((const char *) te->data + (size_t) tok * te->nb[1], g.embd_row.data(), kEmbd);
        }
        // FLE's PLE row: the rows the graph gathered (noted by set_input), converted and scaled as GET_ROWS + SCALE do
        {
            const ggml_tensor * pt = model.per_layer_tok_embd;
            const int hd = (int) model.hparams.ple_head_dim, nh = (int) model.hparams.ple_n_heads;
            if (pt == nullptr || hd * nh != kEmbd || (int) g.ple_idx.size() != nh) {
                fail_once("PLE rows not available (head dim * heads != 2048 or no rows noted)");
                return;
            }
            const auto * tr = ggml_get_type_traits(pt->type);
            if (tr == nullptr || tr->to_float == nullptr) {
                fail_once("per_layer_tok_embd type has no to_float");
                return;
            }
            g.row_tmp.resize(pt->nb[1]);
            const float scale = model.per_layer_tok_embd_s ? model.per_layer_tok_embd_scale : 1.0f;
            for (int h = 0; h < nh; ++h) {
                const int64_t row = g.ple_idx[h];
                if (pt->data != nullptr) {
                    std::memcpy(g.row_tmp.data(), (const char *) pt->data + (size_t) row * pt->nb[1], pt->nb[1]);
                } else {
                    ggml_backend_tensor_get(pt, g.row_tmp.data(), (size_t) row * pt->nb[1], pt->nb[1]);
                }
                tr->to_float(g.row_tmp.data(), g.ple_row.data() + (size_t) h * hd, hd);
            }
            if (scale != 1.0f) {
                for (float & v : g.ple_row) {
                    v *= scale;
                }
            }
        }

        fle_basalt_step_args a{};
        a.pos = (int32_t) g.pending_pos;
        a.token = tok;
        a.embd = g.embd_row.data();
        a.ple_embd = g.ple_row.data();
        a.logits = g.bas_logits.data();
        a.n_vocab = kVocab;
        const int r = api->shadow_step(g.bctx, &a);
        if (r != FLE_BASALT_OK) {
            fail_once(std::string("Basalt step failed (") + std::to_string(r) + "): " + (api->last_error ? api->last_error() : "?"));
            return;
        }

        // compare: FLE's logits (p) against Basalt's (q)
        const float * fl = g.fle_logits.data();
        const float * bl = g.bas_logits.data();
        std::vector<int32_t> idx_f(kVocab), idx_b(kVocab);
        std::iota(idx_f.begin(), idx_f.end(), 0);
        std::iota(idx_b.begin(), idx_b.end(), 0);
        std::partial_sort(idx_f.begin(), idx_f.begin() + kTopN, idx_f.end(), [&](int32_t x, int32_t y) { return fl[x] > fl[y] || (fl[x] == fl[y] && x < y); });
        std::partial_sort(idx_b.begin(), idx_b.begin() + kTopN, idx_b.end(), [&](int32_t x, int32_t y) { return bl[x] > bl[y] || (bl[x] == bl[y] && x < y); });
        double mf = fl[idx_f[0]], mb = bl[idx_b[0]];
        double zf = 0, zb = 0;
        for (int i = 0; i < kVocab; ++i) {
            zf += std::exp((double) fl[i] - mf);
            zb += std::exp((double) bl[i] - mb);
        }
        const double lzf = std::log(zf) + mf, lzb = std::log(zb) + mb;
        double kl = 0;
        for (int i = 0; i < kVocab; ++i) {
            const double lp = (double) fl[i] - lzf;
            const double p = std::exp(lp);
            if (p > 1e-30) {
                kl += p * (lp - ((double) bl[i] - lzb));
            }
        }
        int ov = 0;
        for (int i = 0; i < kTopN; ++i) {
            for (int j = 0; j < kTopN; ++j) {
                if (idx_f[i] == idx_b[j]) {
                    ++ov;
                    break;
                }
            }
        }
        step_rec s{};
        s.pos = g.pending_pos;
        s.tok = tok;
        s.fle_top1 = idx_f[0];
        s.bas_top1 = idx_b[0];
        s.kl = kl;
        s.gap = (double) fl[idx_f[0]] - (double) fl[idx_f[1]];
        s.margin = (double) bl[idx_b[0]] - (double) bl[idx_f[0]];
        s.top10 = ov;
        g.recs.push_back(s);
        if (g.log) {
            std::fprintf(g.log, "%lld %d %d %d %d %.6e %d %.4f %.4f\n", (long long) s.pos, s.tok, s.fle_top1, s.bas_top1, s.fle_top1 == s.bas_top1 ? 1 : 0, s.kl, s.top10,
                         s.gap, s.margin);
            std::fflush(g.log);
        }
        g.ms_post += now_ms() - t0;
        if (g.recs.size() % 64 == 0) {
            g.summary("progress");
        }
    } catch (const std::exception & e) {
        fail_once(std::string("exception in the Basalt step: ") + e.what());
    }
}

namespace {

void shadow_state::summary(const char * why) {
    if (!inited && !broken) {
        return;   // the shadow never started (FLE_BASALT unset or no single-token decode): nothing to say
    }
    if (recs.empty()) {
        if (std::strcmp(why, "end") == 0) {
            std::fprintf(stderr, "fle-basalt shadow summary: no shadow step ran (%llu ubatches skipped)\n", (unsigned long long) n_skipped);
        }
        return;
    }
    const size_t n = recs.size();
    size_t same = 0;
    double sum_kl = 0, sum_ov = 0;
    std::vector<double> kls;
    kls.reserve(n);
    for (const auto & r : recs) {
        same += r.fle_top1 == r.bas_top1 ? 1 : 0;
        sum_kl += r.kl;
        sum_ov += r.top10;
        kls.push_back(r.kl);
    }
    std::sort(kls.begin(), kls.end());
    auto pct = [&](double q) { return kls[std::min(n - 1, (size_t) (q * (double) n))]; };
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "fle-basalt shadow summary (%s): %zu steps, top-1 equal %zu = %.2f %%, KL(FLE||Basalt) mean %.5f median %.5f p90 %.5f p99 %.5f max %.5f, top-10 overlap mean %.2f of 10, "
                  "%llu ubatches skipped, mean hand-over %.2f ms, mean Basalt step+compare %.2f ms",
                  why, n, same, 100.0 * (double) same / (double) n, sum_kl / (double) n, pct(0.5), pct(0.9), pct(0.99), kls.back(), sum_ov / (double) n,
                  (unsigned long long) n_skipped, ms_pre / (double) n, ms_post / (double) n);
    std::fprintf(stderr, "%s\n", buf);
    if (std::strcmp(why, "end") != 0) {
        return;
    }
    // the first deviations with FLE's top-1/top-2 gap
    int shown = 0;
    for (const auto & r : recs) {
        if (r.fle_top1 != r.bas_top1 && shown < 30) {
            std::fprintf(stderr, "  deviation at pos %lld: FLE top-1 %d, Basalt top-1 %d, FLE gap top-1/top-2 %.4f logits, Basalt logit of FLE's top-1 is %.4f below its own top-1, KL %.5f\n",
                         (long long) r.pos, r.fle_top1, r.bas_top1, r.gap, r.margin, r.kl);
            ++shown;
        }
    }
    if (shown == 0) {
        std::fprintf(stderr, "  no top-1 deviation\n");
    }
    if (log) {
        std::fprintf(log, "# SUMMARY %s\n", buf);
        std::fflush(log);
    }
    if (bctx && fle_basalt_get() && fle_basalt_get()->shadow_stats) {
        char sb[512] = {0};
        fle_basalt_get()->shadow_stats(bctx, sb, sizeof(sb));
        std::fprintf(stderr, "  %s\n", sb);
    }
}

shadow_state::~shadow_state() {
    if (vor.th.joinable()) {
        vor.th.join();
    }
    if (!summary_done) {
        summary_done = true;
        summary("end");
        if (mode() == 2 && (n_replaced > 0 || n_handover > 0 || broken)) {
            std::fprintf(stderr,
                         "fle-basalt replace summary: %llu steps computed by Basalt (mean %.2f ms incl. host rows and sync), %llu hand-overs (mean %.2f ms), %llu lazy write-backs (mean %.2f ms), "
                         "%llu cell-check fallbacks, %llu ubatches that were not a single token, %llu skipped hand-overs%s\n",
                         (unsigned long long) n_replaced, n_replaced ? ms_run / (double) n_replaced : 0.0, (unsigned long long) n_handover, n_handover ? ms_hand / (double) n_handover : 0.0,
                         (unsigned long long) n_writeback, n_writeback ? ms_wb / (double) n_writeback : 0.0, (unsigned long long) n_fallback, (unsigned long long) n_released_other,
                         (unsigned long long) n_skipped, broken ? " (BROKEN: Basalt was switched off by a failure)" : "");
            std::fprintf(stderr, "fle-basalt replace summary (S4): %llu windows (%llu rows in all), %llu commits (%llu with a cut, mean %.2f ms), %llu hand-overs with pending rows, %llu skipped for pending rows\n",
                         (unsigned long long) n_win, (unsigned long long) n_win_rows, (unsigned long long) n_commit, (unsigned long long) n_commit_cut,
                         n_commit ? ms_commit / (double) n_commit : 0.0, (unsigned long long) n_handover_pend, (unsigned long long) n_win_skip);
            std::fprintf(stderr, "fle-basalt replace summary (S4 time per replaced ubatch, mean): wait for FLE's queue %.3f ms, host rows %.3f ms, library call %.3f ms, pre-hook (commit, cells) %.3f ms\n",
                         n_replaced ? ms_sync / (double) n_replaced : 0.0, n_replaced ? ms_rows / (double) n_replaced : 0.0, n_replaced ? ms_lib / (double) n_replaced : 0.0,
                         n_replaced ? ms_pre_hook / (double) n_replaced : 0.0);
            std::fprintf(stderr, "fle-basalt replace summary (S6): %llu wait_abort fallbacks to FLE after the library's reruns (then %d ubatches paused each), %llu ubatches paused, "
                         "%llu ubatches of other sequences, %llu in-place T = 1 steps left to FLE (rs_replay)\n",
                         (unsigned long long) n_wait, wait_pause, (unsigned long long) n_paused, (unsigned long long) n_other_seq, (unsigned long long) n_t1_fle);
            if (n_prompt > 0) {   // prefill S0 / stage 1b
                std::fprintf(stderr, "fle-basalt replace summary (prefill): %llu prompt ubatches on Basalt (%llu rows, %llu library calls, host rows %.1f ms), %.1f ms in all, %.0f rows/s%s\n",
                             (unsigned long long) n_prompt, (unsigned long long) n_prompt_rows, (unsigned long long) n_prompt_win, ms_prompt_rows, ms_prompt,
                             ms_prompt > 0 ? (double) n_prompt_rows / ms_prompt * 1000.0 : 0.0, prompt_chain_off ? " (stage 1b chain off: S0 windows)" : "");
            }
            if (n_prompt_save > 0) {
                std::fprintf(stderr, "fle-basalt replace summary (prefill, FLE_PROMPT_SCHNITTFREI): %llu checkpoint states saved inside prompt ubatches\n", (unsigned long long) n_prompt_save);
            }
            if (vor.n_job > 0) {
                std::fprintf(stderr, "fle-basalt replace summary (prefill, FLE_BASALT_PROMPT_VORAUS): rows prepared beside the chain %llu times, taken by %llu ubatches, %llu times other rows; "
                                     "waited %.2f ms in all\n",
                             (unsigned long long) vor.n_job, (unsigned long long) vor.n_take, (unsigned long long) vor.n_miss, vor.ms_wait);
            }
            if (mc != nullptr) {
                std::fprintf(stderr, "fle-basalt replace summary (moe-cache): %llu experts staged by Basalt into FLE's MoE cache (%.2f per window), %llu mirrors after FLE's own graphs\n",
                             (unsigned long long) mc_fills, n_win ? (double) mc_fills / (double) n_win : 0.0, (unsigned long long) mc_mirrors);
            }
            if (mh != nullptr) {
                const uint64_t nj = mh->n_jobs.load(), ne = mh->n_ent.load();
                std::fprintf(stderr, "fle-basalt replace summary (moe-hybrid, LOSSY): %llu CPU jobs (%.2f per window), %llu CPU entries (%.2f per job), %.1f us per job, %llu bad jobs\n",
                             (unsigned long long) nj, n_win ? (double) nj / (double) n_win : 0.0, (unsigned long long) ne, nj ? (double) ne / (double) nj : 0.0,
                             nj ? (double) mh->us_jobs.load() / (double) nj : 0.0, (unsigned long long) mh->n_bad.load());
            }
            if (n_commit_early > 0) {   // V2w
                std::fprintf(stderr, "fle-basalt replace summary (V2w): %llu of %llu commits issued at the seq_rm after the acceptance (beside the draft)\n",
                             (unsigned long long) n_commit_early, (unsigned long long) n_commit);
            }
            if (n_kand_win > 0 || n_kand_pruef_rows > 0) {
                std::fprintf(stderr, "fle-basalt replace summary (V2f): %llu ubatches with candidate lists (%llu rows), %llu whole-row reads on demand, %llu rows with NaN; "
                                     "check (FLE_BASALT_KAND_PRUEF): %llu rows compared, %llu differ\n",
                             (unsigned long long) n_kand_win, (unsigned long long) n_kand_rows, (unsigned long long) n_kand_flush, (unsigned long long) n_kand_nan,
                             (unsigned long long) n_kand_pruef_rows, (unsigned long long) n_kand_pruef_diff);
            }
            if (bctx && fle_basalt_get() && fle_basalt_get()->shadow_stats) {
                char sb[2048] = {0};
                fle_basalt_get()->shadow_stats(bctx, sb, sizeof(sb));
                std::fprintf(stderr, "  %s\n", sb);
            }
        }
    }
    if (log) {
        std::fclose(log);
        log = nullptr;
    }
}

} // namespace

#endif // FLE_BASALT_DECODE

