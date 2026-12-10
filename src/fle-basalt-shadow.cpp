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
#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-model.h"
#undef private
#undef protected

#include "fle-basalt.h"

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
    int64_t             own_pos = -1;            // >= 0: Basalt owns the sequence state (GDN, conv, PLE history); its arena holds the tokens 0..own_pos-1
    llama_memory_hybrid_idx * own_mem = nullptr;
    ggml_backend_sched_t sched = nullptr;
    uint64_t            n_replaced = 0, n_handover = 0, n_writeback = 0, n_fallback = 0, n_released_other = 0, n_dumps = 0;
    double              ms_run = 0, ms_hand = 0, ms_wb = 0;

    ~shadow_state();
    void summary(const char * why);
};

shadow_state g;

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void fail_once(const std::string & s) {
    if (!g.broken) {
        std::fprintf(stderr, "fle-basalt shadow: %s; the shadow is switched off, FLE goes on alone\n", s.c_str());
    }
    g.broken = true;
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
    if (lctx.cparams.n_rs_seq != 0 || lctx.cparams.rs_replay) {
        fail_once("n_rs_seq != 0 (rs_replay): cache_s is not the current state; use a profile without the MTP draft (no -md)");
        return false;
    }
    std::fprintf(stderr, "fle-basalt shadow: n_rs_seq = %u, rs_replay = %d (cache_s is the current state)\n", lctx.cparams.n_rs_seq, (int) lctx.cparams.rs_replay);
    const auto & tmap = llama_internal_get_tensor_map(&model);
    size_t n_host = 0, n_extra = 0;
    for (const auto & kv : tmap) {
        const ggml_tensor * t = kv.second;
        if (t == nullptr || t->data == nullptr || t->buffer == nullptr) {
            continue;
        }
        if (ggml_backend_buffer_is_host(t->buffer)) {
            ++n_host;
            if (kv.first != "token_embd.weight") {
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
    if (const char * lp = std::getenv("FLE_BASALT_SCHATTEN_LOG")) {
        g.log = std::fopen(lp, "w");
        if (g.log) {
            std::fprintf(g.log, "# pos token fle_top1 basalt_top1 same_top1 kl_fle_basalt top10_overlap fle_gap_top1_top2 basalt_margin_of_fle_top1\n");
        }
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
}

namespace {

// FLE's cell pointers of the sequence 0 for the hand-over / write-back.  0 = ok, 1 = this ubatch is skipped (reason in `why`), 2 = a fatal mismatch (`why`).
// full: also check that the sequence is 0..pos-1 with cell index = position (O(pos)) and that the recurrent cell is the state before `pos`.
int build_cells(llama_memory_hybrid_idx * hy, int64_t pos, bool full, fle_basalt_cells & cells, int & rs_cell, std::string & why) {
    llama_kv_cache *         kv = hy->get_mem_attn();
    llama_kv_cache *         ki = hy->get_mem_idx();
    llama_memory_recurrent * rc = hy->get_mem_recr();
    if (full) {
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
    if (rs_cell < 0) {
        why = "no recurrent cell with the sequence";
        return 1;
    }
    if (full && (rc->cells[rs_cell].rs_pend != 0 || rc->cells[rs_cell].pos != pos - 1)) {
        why = "recurrent cell has pending rows or is not at pos-1";
        return 1;
    }
    cells = fle_basalt_cells{};
    cells.pos = (int32_t) pos;
    for (int il = 0; il < kNLayer; ++il) {
        if (il % 4 != 3) {   // GDN layer
            ggml_tensor * s = rc->s_l[il];
            ggml_tensor * r = rc->r_l[il];
            if (s == nullptr || r == nullptr || s->data == nullptr || r->data == nullptr) {
                why = "recurrent state tensor missing, layer " + std::to_string(il);
                return 2;
            }
            if (s->ne[0] != 524288 || r->ne[0] != 24576 || s->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32) {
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
            if (lk->k->type != GGML_TYPE_F16 || lk->v->type != GGML_TYPE_F16 || li->k->type != GGML_TYPE_F16 || lk->k->ne[0] != 512 || lk->v->ne[0] != 512 ||
                li->k->ne[0] != 256) {
                why = "KV/indexer cache is not f16 [512]/[256], layer " + std::to_string(il) + " (the shadow needs -ctk f16 -ctv f16 -fa on)";
                return 2;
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
    if (p == nullptr || p->data == nullptr || p->ne[0] != 73728) {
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
void release_ownership(const char * why) {
    if (g.own_pos < 0) {
        return;
    }
    llama_memory_hybrid_idx * hy = g.own_mem;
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

bool replace_pre(llama_context & lctx, const llama_ubatch & ubatch) {
    const bool single = ubatch.n_tokens == 1 && ubatch.n_seqs == 1 && ubatch.token != nullptr && ubatch.pos != nullptr && ubatch.pos[0] > 0 && !lctx.cparams.embeddings;
    if (g.inited && g.ctx_key != &lctx) {
        return false;   // a second context (e.g. a draft model): not ours
    }
    if (!single || g.broken) {
        if (g.own_pos >= 0) {
            release_ownership(g.broken ? "Basalt switched off" : "FLE computes this ubatch itself");
        }
        if (!single) {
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
        }
        auto * hy = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
        if (hy == nullptr) {
            fail_once("the memory is not llama_memory_hybrid_idx");
            return false;
        }
        const int64_t pos = ubatch.pos[0];
        if (g.own_pos >= 0) {
            if (g.own_mem == hy && g.own_pos == pos) {
                return true;   // Basalt carries on
            }
            // the sequence moved without a memory event: the write-back would give FLE a state that is not the one of its cells
            std::fprintf(stderr, "fle-basalt replace: FATAL: Basalt holds the state of %lld tokens, the next token is at position %lld (a sequence change that was not announced)\n",
                         (long long) g.own_pos, (long long) pos);
            std::abort();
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
        const fle_basalt_api * api = fle_basalt_get();
        const int r = api->shadow_handover(g.bctx, &cells);
        if (r != FLE_BASALT_OK) {
            fail_once(std::string("hand-over failed (") + std::to_string(r) + "): " + (api->last_error ? api->last_error() : "?"));
            return false;
        }
        g.own_pos = pos;
        g.own_mem = hy;
        ++g.n_handover;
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
            std::fprintf(stderr, "fle-basalt replace: hand-over to Basalt at position %lld, %.2f ms\n", (long long) pos, now_ms() - t0);
        }
        return true;
    } catch (const std::exception & e) {
        fail_once(std::string("exception in the hand-over: ") + e.what());
        return false;
    }
}

// FLE's embedding row and PLE row of the token (host), as the S2a shadow computes them
bool compute_rows(const llama_model & model, int32_t tok) {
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
    tr->to_float((const char *) te->data + (size_t) tok * te->nb[1], g.embd_row.data(), kEmbd);
    const ggml_tensor * pt = model.per_layer_tok_embd;
    const int hd = (int) model.hparams.ple_head_dim, nh = (int) model.hparams.ple_n_heads;
    if (pt == nullptr || hd * nh != kEmbd || (int) g.ple_idx.size() != nh) {
        fail_once("PLE rows not available (head dim * heads != 2048 or no rows noted)");
        return false;
    }
    const auto * tp = ggml_get_type_traits(pt->type);
    if (tp == nullptr || tp->to_float == nullptr) {
        fail_once("per_layer_tok_embd type has no to_float");
        return false;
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
        tp->to_float(g.row_tmp.data(), g.ple_row.data() + (size_t) h * hd, hd);
    }
    if (scale != 1.0f) {
        for (float & v : g.ple_row) {
            v *= scale;
        }
    }
    return true;
}

} // namespace

bool fle_basalt_shadow_pre(llama_context & lctx, const llama_ubatch & ubatch) {
    if (mode() == 2) {
        return replace_pre(lctx, ubatch);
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

// S2b: the step instead of graph_compute (the graph is built, its inputs are set, the memory is applied)
bool fle_basalt_replace_run(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res) {
    if (mode() != 2 || g.own_pos < 0) {
        return false;
    }
    try {
        const double t0 = now_ms();
        const fle_basalt_api * api = fle_basalt_get();
        const int64_t pos = ubatch.pos[0];
        auto * hy = g.own_mem;
        // cheap checks of the cells the double write relies on (cell index = position for the new token, nothing else in the cache): O(1)
        bool ok = g.own_pos == pos;
        if (ok) {
            llama_kv_cache * kv = hy->get_mem_attn();
            llama_kv_cache * ki = hy->get_mem_idx();
            llama_memory_recurrent * rc = hy->get_mem_recr();
            const llama_kv_cells & ck = kv->v_cells[0];
            const llama_kv_cells & ci = ki->v_cells[0];
            ok = !ck.is_empty((uint32_t) pos) && ck.pos_get((uint32_t) pos) == pos && ck.get_used() == (uint32_t) pos + 1 &&
                 !ci.is_empty((uint32_t) pos) && ci.pos_get((uint32_t) pos) == pos && ci.get_used() == (uint32_t) pos + 1;
            if (ok) {
                int rs_cell = -1;
                for (uint32_t i = 0; i < rc->size; ++i) {
                    if (rc->cells[i].has_seq_id(0)) {
                        rs_cell = (int) i;
                        break;
                    }
                }
                ok = rs_cell >= 0 && rc->cells[rs_cell].rs_pend == 0 && rc->cells[rs_cell].pos == pos;
            }
        }
        if (!ok) {
            ++g.n_fallback;
            std::fprintf(stderr, "fle-basalt replace: the cell check failed at position %lld, FLE computes this step itself\n", (long long) pos);
            release_ownership("cell check failed");
            return false;
        }
        ggml_tensor * tl = res != nullptr ? res->get_logits() : nullptr;
        if (tl != nullptr && (tl->ne[0] != kVocab || tl->type != GGML_TYPE_F32 || tl->ne[1] != 1 || tl->data == nullptr || ggml_backend_buffer_is_host(tl->buffer))) {
            fail_once("FLE's logits tensor is not a device F32 [248320, 1]");
            release_ownership("logits tensor");
            return false;
        }
        ggml_backend_sched_synchronize(lctx.sched.get());   // FLE's input uploads and the previous logits read are done
        if (!compute_rows(lctx.model, ubatch.token[0])) {
            release_ownership("rows not available");
            return false;
        }
        fle_basalt_step_args a{};
        a.pos = (int32_t) pos;
        a.token = ubatch.token[0];
        a.embd = g.embd_row.data();
        a.ple_embd = g.ple_row.data();
        a.logits = nullptr;
        a.logits_dev = tl != nullptr ? (float *) tl->data : nullptr;
        a.n_vocab = kVocab;
        const int r = api->replace_step(g.bctx, &a);
        if (r != FLE_BASALT_OK) {
            std::fprintf(stderr, "fle-basalt replace: FATAL: Basalt step failed at position %lld (%d): %s\n", (long long) pos, r, api->last_error ? api->last_error() : "?");
            std::abort();
        }
        if (a.plan_err != 0) {
            std::fprintf(stderr, "fle-basalt replace: warning: expert plan error word %d at position %lld\n", a.plan_err, (long long) pos);
        }
        g.own_pos = pos + 1;
        ++g.n_replaced;
        g.ms_run += now_ms() - t0;
        return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "fle-basalt replace: FATAL: exception in the Basalt step: %s\n", e.what());
        std::abort();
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
    // the last 300 cells of the K/V and indexer caches of the 10 QSA layers (f16 rows as stored): the cells the Basalt double write fills during decode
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

void fle_basalt_memory_event(const llama_memory_hybrid_idx * mem_c, int kind) {
    auto * hy = const_cast<llama_memory_hybrid_idx *>(mem_c);
    if (mode() == 2 && g.own_pos >= 0 && g.own_mem == hy) {
        release_ownership(kind == FLE_BASALT_EV_STATE_WRITE ? "state_write (checkpoint / prefix cache)" : "memory change (seq_rm, clear, seq_cp, ...)");
    }
    if (mode() == 2 || mode() == 3) {
        dump_state(hy, kind);
    }
}

void fle_basalt_shadow_post(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res) {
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
            if (bctx && fle_basalt_get() && fle_basalt_get()->shadow_stats) {
                char sb[512] = {0};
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
