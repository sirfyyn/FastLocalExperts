// fle-basalt-shadow.cpp - FLE code (MIT like the rest of FLE), Basalt port M2d step S2a: the shadow mode FLE_BASALT=schatten.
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

bool fle_basalt_shadow_requested() {
    return env_is("FLE_BASALT", "schatten");
}

void fle_basalt_note_ple_rows(const int32_t * idx, size_t n) {
    g.ple_idx.assign(idx, idx + n);
}

void fle_basalt_shadow_pre(llama_context & lctx, const llama_ubatch & ubatch) {
    if (g.broken) {
        return;
    }
    g.pending = false;
    if (ubatch.n_tokens != 1 || ubatch.n_seqs != 1 || ubatch.token == nullptr || ubatch.pos == nullptr || ubatch.pos[0] <= 0) {
        skip("not a single decode token (prefill chunk, image, first token)");   // prefill chunks, images, the very first token: no shadow step (the next one hands everything over again)
        return;
    }
    try {
        const double t0 = now_ms();
        if (!g.inited) {
            g.ctx_key = &lctx;
            if (!shadow_init(lctx)) {
                return;
            }
        } else if (g.ctx_key != &lctx) {
            return;   // a second context (e.g. a draft model): not shadowed
        }
        const fle_basalt_api * api = fle_basalt_get();
        auto * hy = dynamic_cast<llama_memory_hybrid_idx *>(lctx.memory.get());
        if (hy == nullptr) {
            fail_once("the memory is not llama_memory_hybrid_idx");
            return;
        }
        ggml_backend_sched_synchronize(lctx.sched.get());   // FLE's previous step is done, the cells are final
        llama_kv_cache *         kv = hy->get_mem_attn();
        llama_kv_cache *         ki = hy->get_mem_idx();
        llama_memory_recurrent * rc = hy->get_mem_recr();
        const int64_t pos = ubatch.pos[0];
        if (kv->seq_pos_min(0) != 0 || kv->seq_pos_max(0) != pos - 1) {   // the attention cells hold the whole sequence (the recurrent cell only its last position)
            skip("sequence positions are not 0..pos-1");
            return;   // the sequence is not 0..pos-1 (rollback, shift): no step
        }
        // cell index == position (fresh sequence, no shift): the check is the contract of the hand-over
        if (kv->v_cells.size() != 1) {
            fail_once("more than one KV stream");
            return;
        }
        const llama_kv_cells & cl = kv->v_cells[0];
        for (int64_t i = 0; i < pos; ++i) {
            if (cl.is_empty((uint32_t) i) || cl.pos_get((uint32_t) i) != i) {
                skip("KV cells are not in position order");
                return;   // cells are not in position order
            }
        }
        int rs_cell = -1;
        for (uint32_t i = 0; i < rc->size; ++i) {
            if (rc->cells[i].has_seq_id(0)) {
                rs_cell = (int) i;
                break;
            }
        }
        if (rs_cell < 0 || rc->cells[rs_cell].rs_pend != 0 || rc->cells[rs_cell].pos != pos - 1) {
            skip("no recurrent cell with the sequence, or pending rows");
            return;
        }

        fle_basalt_cells cells{};
        cells.pos = (int32_t) pos;
        for (int il = 0; il < kNLayer; ++il) {
            if (il % 4 != 3) {   // GDN layer
                ggml_tensor * s = rc->s_l[il];
                ggml_tensor * r = rc->r_l[il];
                if (s == nullptr || r == nullptr || s->data == nullptr || r->data == nullptr) {
                    fail_once("recurrent state tensor missing, layer " + std::to_string(il));
                    return;
                }
                if (s->ne[0] != 524288 || r->ne[0] != 24576 || s->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32) {
                    fail_once("unexpected recurrent state shape/type, layer " + std::to_string(il));
                    return;
                }
                cells.s[il] = (const char *) s->data + (size_t) rs_cell * s->nb[1];
                cells.r[il] = (const char *) r->data + (size_t) rs_cell * r->nb[1];
            } else {
                const auto * lk = find_layer(kv, il);
                const auto * li = ki ? find_layer(ki, il) : nullptr;
                if (lk == nullptr || li == nullptr || lk->k == nullptr || lk->v == nullptr || li->k == nullptr) {
                    fail_once("KV/indexer layer missing, layer " + std::to_string(il));
                    return;
                }
                if (lk->k->type != GGML_TYPE_F16 || lk->v->type != GGML_TYPE_F16 || li->k->type != GGML_TYPE_F16 || lk->k->ne[0] != 512 || lk->v->ne[0] != 512 ||
                    li->k->ne[0] != 256) {
                    fail_once("KV/indexer cache is not f16 [512]/[256], layer " + std::to_string(il) + " (the shadow needs -ctk f16 -ctv f16 -fa on)");
                    return;
                }
                cells.k[il] = lk->k->data;
                cells.v[il] = lk->v->data;
                cells.idx[il] = li->k->data;
                cells.kv_row_bytes = (int64_t) lk->k->nb[1];
                if ((int64_t) lk->v->nb[1] != cells.kv_row_bytes) {
                    fail_once("K and V rows differ in stride");
                    return;
                }
                cells.idx_row_bytes = (int64_t) li->k->nb[1];
            }
        }
        ggml_tensor * p = rc->p_l[1];
        if (p == nullptr || p->data == nullptr || p->ne[0] != 73728) {
            fail_once("PLE history tensor of layer 1 missing or of unexpected size");
            return;
        }
        cells.ple_hist = (const char *) p->data + (size_t) rs_cell * p->nb[1];
        const int r = api->shadow_handover(g.bctx, &cells);
        if (r != FLE_BASALT_OK) {
            fail_once(std::string("hand-over failed (") + std::to_string(r) + "): " + (api->last_error ? api->last_error() : "?"));
            return;
        }
        g.pending = true;
        g.pending_pos = pos;
        g.ms_pre += now_ms() - t0;
    } catch (const std::exception & e) {
        fail_once(std::string("exception in the hand-over: ") + e.what());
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
    }
    if (log) {
        std::fclose(log);
        log = nullptr;
    }
}

} // namespace

#endif // FLE_BASALT_DECODE
