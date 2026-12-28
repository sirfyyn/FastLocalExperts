#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-moe-cache.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>
#include <atomic>
#include <chrono>
#include <fstream>
#include <string>
#include <thread>
#if defined(__linux__)
#include <cerrno>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#ifdef FLE_BASALT_DECODE
#include "../fle-basalt.h"
#endif
#line 18

// FLE_HC_LR=1 computes the low-rank projection of the hyper-connection (down, SiLU, up, gating, mean, inject) as two kernels
// (ggml_fle_hc_lr_a, ggml_fle_hc_lr_b) for small batches (n_tokens <= 8) with Q8_0 or BF16 weights; F32 activations, not bit-identical to the mul_mat chain.
// The fused gate/mean and combine ops (Rhea's FLE_HC_FUSED) already exist in this tree as ggml_dsv4_hc_pre_gated / ggml_dsv4_hc_post (cparams.fused_dsv4_hc_*, on by default).
static bool fle_hc_lr() {
    static const bool on = [] {
        const char * e = std::getenv("FLE_HC_LR");
        const bool a = e && std::atoi(e) != 0;
        LLAMA_LOG_INFO("[fle-hc-lr] %s (FLE_HC_LR=%s)\n", a ? "low-rank kernels" : "primitive ops", e ? e : "not set");
        return a;
    }();
    return on;
}

// FLE_QSA_ROWS=N (Marble V4, 2026-12-14): the QSA layers score, select and attend the queries of a ubatch in row slices of
// N tokens (at least 64, rounded down to a multiple of 64). The selection mask [n_kv, rows] f16, the indexer scores
// [n_pool, rows] f32 and the top-k of one slice die before the next slice starts, so this part of the compute buffer no
// longer grows with n_kv x ubatch (163,840 cells: about 480 KiB per ubatch token, 1.9 GiB at -ub 4096). The KV and the
// indexer-key stores still run once over the whole ubatch. Every op of the selection works per query row and the flash
// attention only splits its work differently, so the result equals the unsliced graph up to the summation order of the
// attention combine. A ubatch of several streams (non-unified KV) keeps one slice. 0 or unset: the graph as before.
static int64_t fle_qsa_rows() {
    static const int64_t rows = [] {
        const char * e = std::getenv("FLE_QSA_ROWS");
        int64_t n = e ? std::atoll(e) : 0;
        n = n > 0 ? std::max<int64_t>(64, n - n % 64) : 0;
        LLAMA_LOG_INFO("[fle-qsa-rows] %s %" PRId64 " (FLE_QSA_ROWS=%s)\n", n > 0 ? "row slices of" : "off", n, e ? e : "not set");
        return n;
    }();
    return rows;
}

// FLE_QSA_KURZ=1 (16.12.2026): a QSA layer whose K view holds at most indexer_top_k/kpool pools (padded count, so at most 511 real
// pools, about 2,044 positions plus the tail) picks every pool in its top-k anyway, so its selection is fixed by visibility alone:
// the visible pools of the token's sequence plus its tail, the causal set by rank. Then the indexer scores and the top-k are skipped
// (also the indexer query projection, which only feeds them) and the fused top-k mask gets every pool in order with the pool mask
// (0 visible, -inf otherwise) as its score. The mask, and so the attention, is the same as with the indexer: a pool is kept there
// when its score is above -inf, and the score is a finite rectified sum plus that same pool mask. The key store and the pooled
// keys still run, later ubatches read them. The decision uses the padded pool count of the graph, which can_reuse checks.
// Needs the fused top-k mask; without it the indexer runs as before. 0 or unset: the graph as before.
static bool fle_qsa_kurz() {
    static const bool on = [] {
        const char * e = std::getenv("FLE_QSA_KURZ");
        const bool a = e && std::atoi(e) != 0;
        LLAMA_LOG_INFO("[fle-qsa-kurz] %s (FLE_QSA_KURZ=%s)\n", a ? "on: no indexer scores and top-k while every pool is picked" : "off",
                       e ? e : "not set");
        return a;
    }();
    return on;
}

// FLE ablation (Rhea uncensored, 2026-10-10): run-time switch that removes a direction r (the
// "refusal direction") from all writes into the residual stream: x <- x - (x.r) r, for the embedding, the output of every
// attention block, every FFN block and the PLE injection. Because the hyper-connection streams only grow by
// "stream + weight * block output" (build_hc_combine), no stream contains a component along r afterwards:
// this is the same as orthogonalizing the output weights (Arditi et al. 2024), only at run time and for every quant level.
//   FLE_ABLATION=<file>       raw float32; n_embd values (one direction for all layers) or (n_layer+1)*n_embd values
//                             (slot 0 = embedding, slot 1+il = layer il). Each row is normalized to length 1.
//   FLE_ABLATION_LAYERS=a-b   only layers a..b (only with a single direction; a=0 includes the embedding), default all
//   FLE_ABLATION_SCALE=s      strength (default 1.0; 0 = off, 0 < s < 1 partial)
//   FLE_ABLATION_INIT=1       create nodes in the graph, direction comes later via llama_fle_ablation_set (tool fle-ablation)
// Without these variables not a single node is created: the path is exactly the old one.
namespace {
struct fle_abl_state {
    std::mutex                   mu;
    int                          state  = -1;      // -1 not decided yet, 0 off, 1 on
    int64_t                      n_slot = 0;
    int64_t                      n_embd = 0;
    std::vector<float>           host;             // n_slot * n_embd, each row length 1 (or 0)
    struct bank { ggml_context * ctx = nullptr; ggml_backend_buffer_t buf = nullptr; ggml_tensor * t = nullptr; };
    std::map<ggml_backend_buffer_type_t, bank> banks;
};
fle_abl_state & fle_abl() {
    static fle_abl_state * s = new fle_abl_state;   // lives until process exit (no teardown after the CUDA backend)
    return *s;
}
void fle_abl_normalize(std::vector<float> & v, int64_t n_slot, int64_t n_embd, float scale) {
    const float k = std::sqrt(std::max(0.0f, scale));
    for (int64_t s = 0; s < n_slot; ++s) {
        double q = 0.0;
        for (int64_t i = 0; i < n_embd; ++i) { q += (double) v[s*n_embd + i] * v[s*n_embd + i]; }
        const float inv = q > 0.0 ? (float) (k / std::sqrt(q)) : 0.0f;
        for (int64_t i = 0; i < n_embd; ++i) { v[s*n_embd + i] *= inv; }
    }
}
// decide once per process from the environment; true = build nodes
bool fle_abl_active(int64_t n_embd, int64_t n_layer) {
    auto & st = fle_abl();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.state == 0 || st.state == 1) {
        const bool passt = st.state == 1 && st.n_embd == n_embd && st.n_slot == n_layer + 1;
        if (st.state == 1 && !passt) {
            LLAMA_LOG_WARN("[fle-ablation] shape mismatch (set %" PRId64 " slots x %" PRId64 ", graph wants %" PRId64 " x %" PRId64 "): NO ablation nodes\n",
                           st.n_slot, st.n_embd, n_layer + 1, n_embd);
        }
        return passt;
    }
    st.state = 0;
    const char * path = std::getenv("FLE_ABLATION");
    const char * init = std::getenv("FLE_ABLATION_INIT");
    if (!path && !(init && std::atoi(init) != 0)) {
        return false;
    }
    st.n_embd = n_embd;
    st.n_slot = n_layer + 1;
    st.host.assign((size_t) (st.n_slot * n_embd), 0.0f);
    if (path) {
        FILE * f = std::fopen(path, "rb");
        if (!f) { LLAMA_LOG_WARN("[fle-ablation] cannot open %s: off\n", path); return false; }
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<float> raw((size_t) sz / sizeof(float));
        const size_t got = std::fread(raw.data(), sizeof(float), raw.size(), f);
        std::fclose(f);
        if (got != raw.size()) { LLAMA_LOG_WARN("[fle-ablation] short read of %s: off\n", path); return false; }
        float scale = 1.0f;
        if (const char * e = std::getenv("FLE_ABLATION_SCALE")) { scale = (float) std::atof(e); }
        if ((int64_t) raw.size() == n_embd) {
            int a = 0, b = (int) n_layer - 1;
            if (const char * e = std::getenv("FLE_ABLATION_LAYERS")) { std::sscanf(e, "%d-%d", &a, &b); }
            for (int64_t s = 0; s < st.n_slot; ++s) {
                const int64_t il = s - 1;          // slot 0 = embedding counts as layer 0
                if ((il < 0 ? 0 : il) >= a && (il < 0 ? 0 : il) <= b) {
                    std::memcpy(&st.host[(size_t) (s*n_embd)], raw.data(), (size_t) n_embd * sizeof(float));
                }
            }
        } else if ((int64_t) raw.size() == st.n_slot * n_embd) {
            st.host = raw;
        } else {
            LLAMA_LOG_WARN("[fle-ablation] %s has %zu values, expected %" PRId64 " or %" PRId64 ": off\n",
                           path, raw.size(), n_embd, st.n_slot * n_embd);
            return false;
        }
        fle_abl_normalize(st.host, st.n_slot, n_embd, scale);
    }
    st.state = 1;
    int64_t aktiv = 0;
    for (int64_t s = 0; s < st.n_slot; ++s) {
        for (int64_t i = 0; i < n_embd; ++i) { if (st.host[s*n_embd + i] != 0.0f) { ++aktiv; break; } }
    }
    LLAMA_LOG_INFO("[fle-ablation] on: %" PRId64 " of %" PRId64 " slots carry a direction (%s)\n", aktiv, st.n_slot, path ? path : "set later");
    return true;
}
// Tensor [n_embd, n_slot] F32 in the buffer type of the given weight (same card as the layer)
ggml_tensor * fle_abl_bank(const ggml_tensor * anchor) {
    auto & st = fle_abl();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.state != 1 || !anchor || !anchor->buffer) { return nullptr; }
    ggml_backend_buffer_type_t bt = ggml_backend_buffer_get_type(anchor->buffer);
    auto it = st.banks.find(bt);
    if (it != st.banks.end()) { return it->second.t; }
    fle_abl_state::bank b;
    ggml_init_params ip = { /*.mem_size =*/ 2 * ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    b.ctx = ggml_init(ip);
    b.t   = ggml_new_tensor_2d(b.ctx, GGML_TYPE_F32, st.n_embd, st.n_slot);
    ggml_set_name(b.t, "fle_ablation_dirs");
    b.buf = ggml_backend_alloc_ctx_tensors_from_buft(b.ctx, bt);
    if (!b.buf) { ggml_free(b.ctx); LLAMA_LOG_WARN("[fle-ablation] out of memory for the direction bank\n"); return nullptr; }
    ggml_backend_buffer_set_usage(b.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(b.t, st.host.data(), 0, st.host.size() * sizeof(float));
    st.banks[bt] = b;
    return b.t;
}
// x <- x - (x.r) r with r = row `slot` of the bank (zero row = identity)
ggml_tensor * fle_abl_proj(ggml_context * ctx, ggml_tensor * x, ggml_tensor * bank, int slot) {
    ggml_tensor * r  = ggml_view_2d(ctx, bank, bank->ne[0], 1, bank->nb[1], (size_t) slot * bank->nb[1]);
    ggml_tensor * d  = ggml_mul_mat(ctx, r, x);
    ggml_tensor * rr = ggml_repeat(ctx, r, x);
    return ggml_sub(ctx, x, ggml_mul(ctx, rr, d));
}
}

// Set or replace the direction at run time (n_slot = n_layer + 1 rows of n_embd each; zero row = off). Before the first
// graph build the call creates the switch; afterwards it writes into the existing tensors (the graph does not change).
// Rows are NOT normalized here (the caller supplies sqrt(strength) * r_hat); return value 0 = ok.
int32_t llama_fle_ablation_set(const float * dirs, int32_t n_slot, int32_t n_embd) {
    auto & st = fle_abl();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.state == 1 && (st.n_slot != n_slot || st.n_embd != n_embd)) { return -1; }
    st.state  = 1;
    st.n_slot = n_slot;
    st.n_embd = n_embd;
    st.host.assign(dirs, dirs + (size_t) n_slot * n_embd);
    for (auto & kv : st.banks) {
        ggml_backend_tensor_set(kv.second.t, st.host.data(), 0, st.host.size() * sizeof(float));
    }
    return 0;
}

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // RMS per hc stream of the trunk residual, so the gammas load as [n_embd, hc] like the mixer norms
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    // FLE_HC_LR=1: the low-rank projection (down, SiLU, up, sigmoid gate, stream mean, inject) as two kernels for small batches,
    // see ggml_fle_hc_lr_a / ggml_fle_hc_lr_b. Needs the merged [down | inject] weight and Q8_0 or BF16 weights on the device.
    // Not bit-identical to the mul_mat chain (F32 activations instead of the mul_mat activation path).
    const auto fle_lr_type_ok = [](const ggml_tensor * w) {
        return w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_BF16;
    };
    if (fle_hc_lr() && w_down_inject && w_up && nt <= 8 && hc <= 4 && loras->empty() &&
            w_down_inject->buffer && !ggml_backend_buffer_is_host(w_down_inject->buffer) &&
            w_up->buffer && !ggml_backend_buffer_is_host(w_up->buffer) &&
            !model.get_w_scale(w_down_inject) && !model.get_w_scale(w_up) &&
            xn->type == GGML_TYPE_F32 && ggml_is_contiguous(xn) &&
            fle_lr_type_ok(w_down_inject) && fle_lr_type_ok(w_up) &&
            w_down_inject->ne[0] == hc_dim && w_down_inject->ne[1] > hc &&
            w_up->ne[1] == hc_dim && w_up->ne[0] == w_down_inject->ne[1] - hc && w_up->ne[0] <= 512 && w_up->ne[0] % 32 == 0) {
        // (down, SiLU, inject) in one kernel, (up, gating, mean) in the second
        ggml_tensor * a = ggml_fle_hc_lr_a(ctx0, xn, w_down_inject, (int) hc, 1.0f / (float) hc);
        cb(a, "hc_lr_a", il);
        ggml_tensor * fused_mixed = ggml_fle_hc_lr_b(ctx0, xn, a, w_up, (int) hc, 1.0f / (float) hc);
        cb(fused_mixed, "hc_mixed", il);
        ggml_tensor * fused_inject = ggml_view_2d(ctx0, a, hc, nt, a->nb[1], w_up->ne[0] * sizeof(float));
        cb(fused_inject, "hc_inject", il);
        return { fused_mixed, fused_inject };
    }

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

static llm_graph_input_ptr fle_ple_note_input(ggml_context * ctx0, const llama_model & model, const llama_memory_hybrid_idx_context * mctx, int64_t n_tokens);

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    // FLE_GRAPH_STUB_LEAN (default 1, 0 = the stub graph as below; FLE_BASALT_PROMPT_UB's large ubatches are always lean): when the h rows go straight to the
    // h_nextn device buffer, the stub of a prompt ubatch needs no tensor of its row count (embedding, PLE and hc_init rows were 48 KiB per token): only the PLE
    // input's hash, whose rows go to Basalt, and the head over the output rows, whose logits tensor Basalt fills
    // 2 (default since 25.12.2026): the decode windows (up to 8 rows) as well; their graph is built again whenever the row count changes, 1: prompt ubatches only
    static const int fle_lean = [] { const char * e = std::getenv("FLE_GRAPH_STUB_LEAN"); return e == nullptr ? 2 : std::atoi(e); }();
    if (fle_graph_stub_req && (fle_lean >= (n_tokens > 8 ? 1 : 2) || n_tokens > (int64_t) cparams.n_ubatch) && !cparams.embeddings &&
            (!cparams.embeddings_nextn || h_nextn_dev != nullptr) &&
            std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; })) {
        fle_graph_stub_built = true;
        if (hparams.ple_n_heads > 0) {
            res->add_input(fle_ple_note_input(ctx0, model, static_cast<const llama_memory_hybrid_idx_context *>(mctx), n_tokens));
        }
        ggml_tensor * out_rows = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, hc, n_outputs);
        ggml_set_input(out_rows);
        ggml_set_name(out_rows, "fle_stub_rows");
        hc_mix stub_mix = build_hc_mix(out_rows, model.hc_head_norm, model.hc_head_down, model.hc_head_up, nullptr, nullptr, -1);
        cb(stub_mix.cur, "result_norm", -1);
        res->t_embd = stub_mix.cur;
        res->t_logits = build_lora_mm(model.output, stub_mix.cur, model.output_s);
        cb(res->t_logits, "result_output", -1);
        return;
    }

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // FLE ablation: remove the direction from every write into the residual (only with FLE_ABLATION / FLE_ABLATION_INIT)
    const bool abl_on = fle_abl_active(n_embd, n_layer);
    auto abl = [&](ggml_tensor * x, int slot, int il_anchor) -> ggml_tensor * {
        if (!abl_on) {
            return x;
        }
        ggml_tensor * bank = fle_abl_bank(model.layers[il_anchor].hc_attn_norm);
        return bank ? fle_abl_proj(ctx0, x, bank, slot) : x;
    };

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * inp_abl = abl(inpL, 0, 0);
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inp_abl, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    // FLE_DFLASH_HCMIX=1: DFlash tap like Basalt/SGLang = block input of the layer (mixed rows of the hc read, after the PLE),
    // otherwise as before the mean of the raw strands at the layer start (Tess 04.12.2026).
    static const bool fle_dflash_hcmix = [] { const char * v = std::getenv("FLE_DFLASH_HCMIX"); return v != nullptr && std::atoi(v) != 0; }();
    // FLE_HC_PF=1 (Tess prefill, 10.12.2026): the combine after a block and the next mix run through fle_hc_pf_a/b around the two GEMMs
    // (n_tokens > 8, F16 hc weights): one pass for residual + norm + F16 copy, one for residual + gated stream mean (TESS-PREFILL.md).
    static const bool fle_hc_pf = [] {
        const char * e = std::getenv("FLE_HC_PF");
        const bool a = e != nullptr && std::atoi(e) != 0;
        LLAMA_LOG_INFO("[fle-hc-pf] %s (FLE_HC_PF=%s)\n", a ? "hc combine + mix fused around the prefill GEMMs" : "off", e ? e : "not set");
        return a;
    }();
    auto hc_pf_ok = [&](ggml_tensor * res, ggml_tensor * w_down_inject, ggml_tensor * w_up) {
        return fle_hc_pf && res->ne[2] > 8 && w_down_inject != nullptr && w_up != nullptr &&
               w_down_inject->type == GGML_TYPE_F16 && w_up->type == GGML_TYPE_F16 && cparams.fused_dsv4_hc_pre && loras->empty() && hc <= 4;
    };
    auto hc_pf = [&](ggml_tensor * res, ggml_tensor * block_out, ggml_tensor * inject, ggml_tensor * w_norm, ggml_tensor * w_up,
                     ggml_tensor * w_down_inject, int il_mix, ggml_tensor ** res_out) -> hc_mix {
        const int64_t nt = res->ne[2];
        ggml_tensor * x16 = ggml_fle_hc_pf_a(ctx0, res, block_out, inject, w_norm, hparams.f_norm_rms_eps);
        cb(x16, "hc_pf_xn16", il_mix);
        ggml_tensor * lo_inject = ggml_scale(ctx0, ggml_mul_mat(ctx0, w_down_inject, x16), 1.0f / (float) hc);
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo  = ggml_silu(ctx0, ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0));
        ggml_tensor * inj = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inj, "hc_inject", il_mix);
        ggml_tensor * gate = ggml_mul_mat(ctx0, w_up, lo);
        cb(gate, "hc_gate", il_mix);
        ggml_tensor * b = ggml_fle_hc_pf_b(ctx0, res, block_out, inject, w_norm, gate, hparams.f_norm_rms_eps, 1.0f / (float) hc);
        *res_out = ggml_view_3d(ctx0, b, n_embd, hc, nt, n_embd*sizeof(float), n_embd*hc*sizeof(float), 0);
        ggml_tensor * mixed = ggml_view_2d(ctx0, b, n_embd, nt, n_embd*sizeof(float), (size_t) n_embd*hc*nt*sizeof(float));
        cb(mixed, "hc_mixed", il_mix);
        return { mixed, inj };
    };
    hc_mix fle_pf_next = { nullptr, nullptr };
    bool   fle_pf_have = false;

    // FLE_GRAPH_STUB (22.12.2026): Basalt's prompt chain computes this ubatch and writes logits and h_nextn into this graph's tensors,
    // so the layers are left out (not when the layer inputs or the embeddings are read from the graph)
    const bool fle_stub = fle_graph_stub_req && !cparams.embeddings &&
            std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(), [](bool b) { return b; });
    if (fle_stub) {
        fle_graph_stub_built = true;
    }

    for (int il = 0; !fle_stub && il < n_layer; ++il) {
        const bool want_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        if (want_layer_inp && !fle_dflash_hcmix) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
            res_hc = abl(res_hc, 1 + il, il);
        }

        hc_mix attn_mix = fle_pf_have ? fle_pf_next : build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        fle_pf_have = false;
        ggml_tensor * cur = attn_mix.cur;
        if (want_layer_inp && fle_dflash_hcmix) {
            res->t_layer_inp[il] = ggml_cont(ctx0, attn_mix.cur);
            cb(res->t_layer_inp[il], "layer_inp_hcmix", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }
        cur = abl(cur, 1 + il, il);

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        hc_mix ffn_mix = { nullptr, nullptr };
        if (hc_pf_ok(res_hc, model.layers[il].hc_ffn_down_inject, model.layers[il].hc_ffn_up)) {
            ggml_tensor * res_new = nullptr;
            ffn_mix = hc_pf(res_hc, cur, attn_mix.inject, model.layers[il].hc_ffn_norm, model.layers[il].hc_ffn_up,
                    model.layers[il].hc_ffn_down_inject, il, &res_new);
            res_hc = res_new;
            cb(res_hc, "hc_combine", il);
        } else {
            res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

            ffn_mix = build_hc_mix(res_hc,
                    model.layers[il].hc_ffn_norm,
                    model.layers[il].hc_ffn_down,
                    model.layers[il].hc_ffn_up,
                    model.layers[il].hc_ffn_inject,
                    model.layers[il].hc_ffn_down_inject,
                    il);
        }
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cur = abl(cur, 1 + il, il);
        cb(cur, "ffn_out", il);

        if (il + 1 < n_layer && !hparams.is_ple(il + 1) &&
                hc_pf_ok(res_hc, model.layers[il + 1].hc_attn_down_inject, model.layers[il + 1].hc_attn_up)) {
            ggml_tensor * res_new = nullptr;
            fle_pf_next = hc_pf(res_hc, cur, ffn_mix.inject, model.layers[il + 1].hc_attn_norm, model.layers[il + 1].hc_attn_up,
                    model.layers[il + 1].hc_attn_down_inject, il + 1, &res_new);
            fle_pf_have = true;
            res_hc = res_new;
            cb(res_hc, "hc_combine", il);
        } else {
            res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);
        }

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// Patch 33: vocabulary shortlist for the MTP draft head (idea from VocabTrim, arXiv 2506.22694; SpecVocab, arXiv 2602.13836).
// The draft head reads the whole output matrix on every pass (248,320 x 2560, Q6_K, 0.52 GB, about 0.7 ms). With FLE_MTP_VOCAB=<file> it computes only the rows
// of a shortlist (token ids sorted by frequency, one per line, '#' = comment; FLE_MTP_VOCAB_N = the first N of them, default all).
// Control, user-defined and end-of-generation tokens (CONTROL, USER_DEFINED, EOG) are always added. The sub-matrix [n_embd, N] is created once at the first graph build in the same
// buffer type as the output matrix (rows copied raw, same quant type); the N logits are scattered back to their token ids in the graph,
// all others are set to -inf. The logit row therefore stays n_vocab wide: the context buffer, sampler and backend sampler see the same shape as before.
// Only the draft changes; the target verifies over the full vocabulary as before, so the output stays exact. Without FLE_MTP_VOCAB: the old path.
// Ids are ascending: at N = full vocabulary the sub-matrix is the output matrix and the scatter is the identity (check for identical drafts).
namespace {
struct fle_mtp_vocab_state {
    bool                  off    = false;   // list rejected or not set: never try again
    const ggml_tensor   * source = nullptr; // output matrix w_sub was built from
    ggml_context        * ctx    = nullptr;
    ggml_backend_buffer_t buf    = nullptr;
    ggml_tensor         * w_sub  = nullptr; // [n_embd, N], type of the output matrix
    ggml_tensor         * ids    = nullptr; // [N] I32: shortlist index -> token id (ascending)
};
}

// deliberately never freed: lives as long as the model in the process (one server, one model); tearing it down in a static destructor
// would run after the CUDA backend has been torn down.
static fle_mtp_vocab_state & fle_mtp_vocab() {
    static fle_mtp_vocab_state s;
    return s;
}

static std::vector<int32_t> fle_mtp_vocab_read(const llama_model & model, const char * path, int64_t n_vocab) {
    std::vector<int32_t> list;
    FILE * f = std::fopen(path, "r");
    if (f == nullptr) {
        LLAMA_LOG_WARN("[fle-mtp-vocab] %s not readable: shortlist off\n", path);
        return list;
    }
    const char * n_env = std::getenv("FLE_MTP_VOCAB_N");
    const int64_t n_max = n_env && *n_env ? std::atoll(n_env) : n_vocab;
    std::vector<uint8_t> in_list(n_vocab, 0);
    char line[256];
    int64_t n_list = 0, n_dropped = 0;
    while (std::fgets(line, sizeof(line), f) != nullptr && n_list < n_max) {
        char * z = line;
        while (*z == ' ' || *z == '\t') {
            ++z;
        }
        if (*z == '#' || *z == '\n' || *z == '\r' || *z == '\0') {
            continue;
        }
        char * end = nullptr;
        const long long id = std::strtoll(z, &end, 10);
        if (end == z || id < 0 || id >= n_vocab) {
            ++n_dropped;
            continue;
        }
        if (!in_list[id]) {
            in_list[id] = 1;
            ++n_list;
        }
    }
    std::fclose(f);
    int64_t n_mandatory = 0;
    for (int64_t id = 0; id < n_vocab; ++id) {
        const llama_token_attr a = model.vocab.token_get_attr((llama_token) id);
        const bool mandatory = model.vocab.is_eog((llama_token) id) ||
                               (a & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN));
        if (mandatory && !in_list[id]) {
            in_list[id] = 1;
            ++n_mandatory;
        }
        if (in_list[id]) {
            list.push_back((int32_t) id);   // ascending
        }
    }
    LLAMA_LOG_INFO("[fle-mtp-vocab] %s: %" PRId64 " tokens from the list (N = %" PRId64 "), %" PRId64 " mandatory tokens added, %" PRId64 " lines dropped, %zu of %" PRId64 " in total\n",
                   path, n_list, n_max, n_mandatory, n_dropped, list.size(), n_vocab);
    return list;
}

// FLE_MTP_HNORM_VOLL (after llama.cpp PR 33778 by Aman Gupta, MIT): one RMS over the whole hc*n_embd residual in front of the draft head, as heads trained that way expect; else one RMS
// per hc stream, the convention MTP v2 / v3 were trained with.  Unset: the draft file's field fle.mtp.hnorm ("voll") decides, and the variable is set for Basalt's kernels, which read it
// at the first draft row (this graph is built before, when the context is reserved).
static bool fle_mtp_hnorm_voll(const llama_model & model) {
    static const bool voll = [&] {
        const char * e = std::getenv("FLE_MTP_HNORM_VOLL");
        if (e != nullptr && *e != 0) {
            return std::atoi(e) != 0;
        }
        const auto it = model.gguf_kv.find("fle.mtp.hnorm");
        if (it == model.gguf_kv.end() || it->second != "voll") {
            return false;
        }
#ifdef _WIN32
        _putenv_s("FLE_MTP_HNORM_VOLL", "1");
#else
        setenv("FLE_MTP_HNORM_VOLL", "1", 1);
#endif
        LLAMA_LOG_INFO("fle-mtp: the draft head's input norm runs over the whole width (fle.mtp.hnorm)\n");
        return true;
    }();
    return voll;
}

// Returns the sub-matrix (and the mapping in *ids) or nullptr = old path.
static ggml_tensor * fle_mtp_vocab_sub(const llama_model & model, ggml_tensor * head_w, ggml_tensor * head_s, ggml_tensor ** ids) {
    auto & st = fle_mtp_vocab();
    if (st.off) {
        return nullptr;
    }
    if (st.w_sub != nullptr && st.source == head_w) {
        *ids = st.ids;
        return st.w_sub;
    }
    const char * path = std::getenv("FLE_MTP_VOCAB");
    if (path == nullptr || *path == '\0') {
        st.off = true;
        return nullptr;
    }
    if (st.w_sub != nullptr) {
        LLAMA_LOG_WARN("[fle-mtp-vocab] second output matrix in the process: shortlist only for the first, old path here\n");
        return nullptr;
    }
    const int64_t n_vocab = model.vocab.n_tokens();
    ggml_backend_buffer_t src_buf = head_w->buffer;
    if (src_buf == nullptr || head_w->data == nullptr) {
        // dry-run graph (memory estimate before the weights are allocated): old path here, the shortlist is decided at the real build
        return nullptr;
    }
    const char * reason = nullptr;
    if (head_w->ne[1] != n_vocab || ggml_n_dims(head_w) != 2 || !ggml_is_contiguous(head_w)) {
        reason = "output matrix does not have the shape [n_embd, n_vocab]";
    } else if (head_s != nullptr && ggml_nelements(head_s) != 1) {
        reason = "output matrix has row scales (output_s)";
    } else {
        const char * bt = ggml_backend_buft_name(ggml_backend_buffer_get_type(src_buf));
        if (std::strstr(bt, "Split") != nullptr || std::strstr(bt, "REPACK") != nullptr || std::strstr(bt, "repack") != nullptr) {
            reason = "output matrix buffer type has its own row format";
        }
    }
    if (reason != nullptr) {
        LLAMA_LOG_WARN("[fle-mtp-vocab] %s: shortlist off\n", reason);
        st.off = true;
        return nullptr;
    }

    const std::vector<int32_t> list = fle_mtp_vocab_read(model, path, n_vocab);
    const int64_t n_sub = (int64_t) list.size();
    if (n_sub == 0) {
        st.off = true;
        return nullptr;
    }

    ggml_init_params ip = { /*.mem_size =*/ 2 * ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    st.ctx   = ggml_init(ip);
    st.w_sub = ggml_new_tensor_2d(st.ctx, head_w->type, head_w->ne[0], n_sub);
    st.ids   = ggml_new_tensor_1d(st.ctx, GGML_TYPE_I32, n_sub);
    ggml_set_name(st.w_sub, "fle_mtp_vocab_w");
    ggml_set_name(st.ids,   "fle_mtp_vocab_ids");
    // the whole output matrix may live in host memory (-otd "^output\\.weight$=CPU", 0.5 GB of device memory less): the shortlist still goes to the draft layer's device
    ggml_backend_buffer_t dst_buf = src_buf;
    if (ggml_backend_buffer_is_host(src_buf)) {
        for (const auto & layer : model.layers) {
            if (layer.nextn.eh_proj != nullptr && layer.nextn.eh_proj->buffer != nullptr) {
                dst_buf = layer.nextn.eh_proj->buffer;
            }
        }
    }
    st.buf = ggml_backend_alloc_ctx_tensors_from_buft(st.ctx, ggml_backend_buffer_get_type(dst_buf));
    if (st.buf == nullptr) {
        LLAMA_LOG_WARN("[fle-mtp-vocab] out of memory for the sub-matrix (%.1f MB): shortlist off\n", ggml_nbytes(st.w_sub) / 1e6);
        ggml_free(st.ctx);
        st = fle_mtp_vocab_state{};
        st.off = true;
        return nullptr;
    }
    ggml_backend_buffer_set_usage(st.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // read the rows in blocks of 8192 (17 MB for Q6_K), copy out the selected ones, upload once.
    const size_t rs = head_w->nb[1];
    GGML_ASSERT(rs == ggml_row_size(head_w->type, head_w->ne[0]));
    std::vector<uint8_t> packed((size_t) n_sub * rs);
    const int64_t B = 8192;
    std::vector<uint8_t> blk((size_t) B * rs);
    size_t k = 0;
    for (int64_t r0 = 0; r0 < n_vocab && k < list.size(); r0 += B) {
        const int64_t r1 = std::min(n_vocab, r0 + B);
        if (list[k] >= r1) {
            continue;
        }
        ggml_backend_tensor_get(head_w, blk.data(), (size_t) r0 * rs, (size_t) (r1 - r0) * rs);
        for (; k < list.size() && list[k] < r1; ++k) {
            std::memcpy(packed.data() + k * rs, blk.data() + (size_t) (list[k] - r0) * rs, rs);
        }
    }
    GGML_ASSERT(k == list.size());
    ggml_backend_tensor_set(st.w_sub, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(st.ids, list.data(), 0, list.size() * sizeof(int32_t));
    st.source = head_w;

    LLAMA_LOG_INFO("[fle-mtp-vocab] sub-matrix %" PRId64 " x %" PRId64 " %s created (%.1f MB in %s instead of %.1f MB per draft pass)\n",
                   head_w->ne[0], n_sub, ggml_type_name(head_w->type), ggml_nbytes(st.w_sub) / 1e6,
                   ggml_backend_buffer_name(st.buf), ggml_nbytes(head_w) / 1e6);
    *ids = st.ids;
    return st.w_sub;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    // FLE ablation: the draft block writes into the same stream; use the direction of the last target layer (FLE_ABLATION_MTP=0 turns it off)
    const char * abl_mtp_env = std::getenv("FLE_ABLATION_MTP");
    const bool abl_mtp_on = fle_abl_active(n_embd, il) && (abl_mtp_env == nullptr || std::atoi(abl_mtp_env) != 0);
    auto abl_mtp = [&](ggml_tensor * x) -> ggml_tensor * {
        if (!abl_mtp_on) {
            return x;
        }
        ggml_tensor * bank = fle_abl_bank(layer.hc_attn_norm);
        return bank ? fle_abl_proj(ctx0, x, bank, il) : x;
    };

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;
#ifdef FLE_BASALT_DECODE
    if (fle_basalt_mtp_name_h()) { ggml_set_name(h, "fle_mtp_h_in"); ggml_set_output(h); }   // V2b/V2c: Basalt reads the input h rows of the draft graph
#endif
#line 1013

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * h_norm = fle_mtp_hnorm_voll(model)
        ? ggml_reshape_3d(ctx0, build_norm(ggml_reshape_2d(ctx0, h, hc*n_embd, n_tokens), ggml_reshape_1d(ctx0, layer.nextn.hnorm, hc*n_embd), nullptr, LLM_NORM_RMS, il), n_embd, hc, n_tokens)
        : build_norm(ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0)); // [n_embd, hc, n_tokens]
    res_hc = abl_mtp(res_hc);
    cb(res_hc, "mtp_eh_proj", il);

    // FLE_GRAPH_STUB=3: Basalt computes this draft ubatch and writes logits and h_nextn into this graph's tensors: the block is left out
    const bool fle_stub = fle_graph_stub_req && !cparams.embeddings;
    if (fle_stub) {
        fle_graph_stub_built = true;
    }

    ggml_tensor * cur = nullptr;
    if (!fle_stub) {
        hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
        cur    = attn_mix.cur;
        cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        cur    = abl_mtp(cur);
        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
        cur    = ffn_mix.cur;
        cur    = build_layer_ffn(cur, il);
        cur    = abl_mtp(cur);
        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);
    }

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // FLE_MTP_VOCAB: shortlist (see fle_mtp_vocab_sub); without it the old path. Only for 1 to 16 output rows (draft steps):
    // the reservation graph (n_outputs = n_ubatch) and the catch-up without logits stay on the old path, otherwise the compute buffer would grow
    // by two times [n_vocab, n_ubatch] F32. The sub-matrix is still created at the first graph build (reservation when the context is created).
    ggml_tensor * sub_ids = nullptr;
    ggml_tensor * sub_w   = cur->ne[1] > 0 ? fle_mtp_vocab_sub(model, model.output, model.output_s, &sub_ids) : nullptr;
    if (sub_w != nullptr && cur->ne[1] <= 16) {
        const int64_t n_out = cur->ne[1];
        const int64_t n_sub = sub_w->ne[1];
        ggml_tensor * short_logits = build_lora_mm(sub_w, cur, model.output_s);        // [N, T]
        cb(short_logits, "mtp_logits_short", -1);
        // FLE_MTP_ARGMAX_GPU=1 (default off): the greedy draft token per output row on the device (argmax over the shortlist, mapped to the token id), an own
        // output node "fle_mtp_argmax" [1, T] I32. llama_context reads only these 4 bytes per row; the logits row stays on the device (read on demand).
        static const bool fle_am_gpu = [] { const char * e = std::getenv("FLE_MTP_ARGMAX_GPU"); return e != nullptr && *e == '1'; }();
        if (fle_am_gpu) {
            ggml_tensor * am  = ggml_argmax(ctx0, short_logits);                                       // [T] I32, shortlist index
            ggml_tensor * tok = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, sub_ids, 1, n_sub), am);    // [1, T] I32, token id
            ggml_set_name(tok, "fle_mtp_argmax");
            ggml_set_output(tok);
            ggml_build_forward_expand(gf, tok);
        }
        // scatter back by rows: [T, n_vocab] filled with -inf, row ids[j] = column j of short_logits
        ggml_tensor * transposed = n_out == 1 ? ggml_reshape_2d(ctx0, short_logits, 1, n_sub)
                                              : ggml_cont(ctx0, ggml_transpose(ctx0, short_logits)); // [T, N]
        ggml_tensor * full = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_out, model.output->ne[1]), -INFINITY);
        full = ggml_set_rows(ctx0, full, transposed, sub_ids);                         // [T, n_vocab]
        cur  = ggml_cont(ctx0, ggml_transpose(ctx0, full));                            // [n_vocab, T], its own node (not a view) as the output
    } else {
        cur = build_lora_mm(model.output, cur, model.output_s);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();

        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        int                                     il) {
    ggml_tensor * pooled = nullptr;
    ggml_tensor * q      = build_qsa_idx(mctx_hyb, inp_kpool, cur, inp_pos, &pooled, il);

    return build_qsa_sel_rows(inp_kpool, q, pooled, 0, n_tokens, il);
}

// the indexer half that runs once per ubatch: store the raw keys, re-pool the blocks this ubatch completes, gather all
// pooled keys (*pooled_out, [idx_dim, 1, n_pool]) and return the indexer queries [idx_dim, n_idx_h, n_tokens]
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_idx(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor **                          pooled_out,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
    // the older pools come from the rows earlier ubatches wrote
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    *pooled_out = pooled;
    return q;
}

// the per-query half: scores, top blocks and the additive mask [n_kv, n_rows] of the query rows t0 .. t0 + n_rows - 1
// (all rows: the whole ubatch); every op here works per query row
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel_rows(
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           q_all,
        ggml_tensor *                           pooled,
        int64_t                                 t0,
        int64_t                                 n_rows,
        int                                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];

    GGML_ASSERT(t0 >= 0 && n_rows > 0 && t0 + n_rows <= q_all->ne[2]);

    const bool whole = t0 == 0 && n_rows == q_all->ne[2];

    ggml_tensor * q         = q_all;
    ggml_tensor * pool_mask = inp_kpool->pool_mask;
    ggml_tensor * tail_idxs = inp_kpool->tail_idxs;
    if (!whole) {
        q = ggml_view_3d(ctx0, q_all, q_all->ne[0], q_all->ne[1], n_rows, q_all->nb[1], q_all->nb[2], t0*q_all->nb[2]);
        // the views of the host inputs once per slice for all QSA layers, so the device holds one copy of each (see qsa_row_views)
        auto it = qsa_row_views.find({ pool_mask, t0 });
        if (it == qsa_row_views.end()) {
            qsa_row_view v;
            v.pool_mask = ggml_view_2d(ctx0, pool_mask, pool_mask->ne[0], n_rows, pool_mask->nb[1], t0*pool_mask->nb[1]);
            v.tail_idxs = ggml_view_2d(ctx0, tail_idxs, tail_idxs->ne[0], n_rows, tail_idxs->nb[1], t0*tail_idxs->nb[1]);
            it = qsa_row_views.emplace(std::make_pair(pool_mask, t0), v).first;
        }
        GGML_ASSERT(it->second.pool_mask->ne[1] == n_rows && it->second.tail_idxs->view_src == tail_idxs);
        pool_mask = it->second.pool_mask;
        tail_idxs = it->second.tail_idxs;
    }

    // FLE_QSA_KURZ: every pool is picked, so only visibility decides (see fle_qsa_kurz)
    if (fle_qsa_kurz() && cparams.fused_top_k_mask && n_pool <= (int64_t) (hparams.indexer_top_k / kpool)) {
        if (qsa_kurz_score == nullptr) {
            // once per graph for all QSA layers and slices: the pool mask as an f32 score and the pool numbers 0 .. n_pool - 1 per row
            const int64_t n_all = inp_kpool->pool_mask->ne[1];
            qsa_kurz_score = ggml_cast(ctx0, inp_kpool->pool_mask, GGML_TYPE_F32);
            cb(qsa_kurz_score, "qsa_kurz_score", -1);
            ggml_tensor * ones = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_pool, n_all), 1.0f);
            qsa_kurz_top = ggml_cast(ctx0, ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ones), 1.0f, -1.0f), GGML_TYPE_I32);
            cb(qsa_kurz_top, "qsa_kurz_top", -1);

            static bool gemeldet = false;
            if (!gemeldet) {
                gemeldet = true;
                LLAMA_LOG_INFO("[fle-qsa-kurz] first graph without indexer scores: %" PRId64 " pools (padded), %" PRId64 " tokens\n",
                               n_pool, n_all);
            }
        }
        GGML_ASSERT(qsa_kurz_score->ne[0] == n_pool && qsa_kurz_top->ne[0] == n_pool);

        ggml_tensor * score_k = qsa_kurz_score;
        ggml_tensor * top_k   = qsa_kurz_top;
        if (!whole) {
            score_k = ggml_view_2d(ctx0, score_k, n_pool, n_rows, score_k->nb[1], t0*score_k->nb[1]);
            top_k   = ggml_view_2d(ctx0, top_k,   n_pool, n_rows, top_k->nb[1],   t0*top_k->nb[1]);
        }
        GGML_ASSERT(kpool*n_pool + tail_idxs->ne[0] == inp_kpool->n_sel);

        const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score_k, inp_kpool->pool_idxs, tail_idxs); // [n_kv, n_rows]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_rows), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, pool_mask); // [n_pool, n_rows]
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_rows], unordered
    cb(top_k, "indexer_top_k", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, tail_idxs); // [n_kv, n_rows]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_rows)); // [kpool, n_top_pool*n_rows]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_rows);
    sel_idx = ggml_concat(ctx0, sel_idx, tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_rows, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_rows);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_rows, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_rows);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_rows), top_k); // [1, n_top_pool, n_rows]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_rows, 1), kpool*n_top_pool, n_rows);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_rows]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_rows, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_rows, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    // the selection replaces the kq_mask: split it into the streams of the K view
    const int64_t n_stream = k->ne[3];
    GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
    sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
    cb(sel, "kq_mask_qsa", il);

    ggml_tensor * cur = build_attn_mha(q, k, v, nullptr, sel, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

// FLE_QSA_ROWS: build_attn_qsa with the selection built and attended in slices of `rows` query rows. The K/V store runs
// once for the whole ubatch first, so every slice reads the same cache as the unsliced graph. Each slice's output is
// expanded into the graph before the next slice is built: its mask, scores and top-k are dead by then and the allocator
// hands their memory to the next slice. The outputs are joined along the token axis.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa_rows(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             idx_q,
        ggml_tensor *             idx_pooled,
        int64_t                   rows,
        float                     kq_scale,
        int                       il) {
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache, once for all rows
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    const int64_t n_sel    = inp_kpool->n_sel;
    const int64_t n_stream = k->ne[3];
    const int64_t n_q      = q_cur->ne[2];
    GGML_ASSERT(n_q == idx_q->ne[2]);

    ggml_tensor * cur = nullptr;

    if (n_stream != 1) {
        // several streams split the token axis by sequence: keep one slice, as build_attn_qsa
        ggml_tensor * sel = build_qsa_sel_rows(inp_kpool, idx_q, idx_pooled, 0, n_q, il);
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        cur = build_attn_mha(q_cur, k, v, nullptr, sel, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    } else {
        for (int64_t t0 = 0; t0 < n_q; t0 += rows) {
            const int64_t n_rows = std::min<int64_t>(rows, n_q - t0);

            ggml_tensor * sel = build_qsa_sel_rows(inp_kpool, idx_q, idx_pooled, t0, n_rows, il);
            GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] == n_rows);
            sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], n_rows, 1, 1);
            cb(sel, "kq_mask_qsa", il);

            ggml_tensor * q_rows = ggml_view_3d(ctx0, q_cur, q_cur->ne[0], q_cur->ne[1], n_rows,
                    q_cur->nb[1], q_cur->nb[2], t0*q_cur->nb[2]);

            ggml_tensor * out = build_attn_mha(q_rows, k, v, nullptr, sel, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
            cur = cur ? ggml_concat(ctx0, cur, out, 1) : out;
            ggml_build_forward_expand(gf, cur);
        }
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    // FLE_QSA_ROWS: a ubatch longer than one slice runs the indexer's per-query half and the attention slice by slice
    const int64_t qsa_rows = qsa ? fle_qsa_rows() : 0;

    ggml_tensor * sel        = nullptr;
    ggml_tensor * idx_q      = nullptr;
    ggml_tensor * idx_pooled = nullptr;
    if (qsa && qsa_rows > 0 && n_tokens > qsa_rows) {
        idx_q = build_qsa_idx(mctx_hyb, inp_kpool, cur, inp_pos, &idx_pooled, il);
    } else if (qsa) {
        sel = build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, il);
    }

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (idx_q) {
        cur = build_attn_qsa_rows(inp, Qcur, Kcur, Vcur, inp_kpool, idx_q, idx_pooled, qsa_rows, kq_scale, il);
    } else if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs, nullptr, true); // FLE_RS_VIEW
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
            model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
            model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    // shared experts, as in the Qwen3Next reference
    auto build_shexp = [&]() {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);
        return ffn_shexp;
    };

    // FLE_MOE_HYBRID (Marble V5c): the shared expert is built first and placed behind the hits of the MoE cache, so the device
    // computes it while the CPU computes the misses (same ops, only their order in the graph changes)
    ggml_tensor * shexp_early = nullptr;
    if (moe_cache != nullptr && moe_cache->hybrid() && model.layers[il].ffn_up_shexp != nullptr) {
        shexp_early = build_shexp();
        fle_early_extra = shexp_early;
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);
    fle_early_extra = nullptr;

    if (shexp_early != nullptr) {
        cur = ggml_add(ctx0, moe_out, shexp_early);
        cb(cur, "ffn_out", il);
    } else if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp = build_shexp();
        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// --- FLE: the n-gram table (PLE) beside the graph ------------------------------------------------------------------------------------------
// The table (38 GiB for Tess) is mapped and read row by row, ple_n_heads rows a token, each on a page of its own. In RAM that costs 0.02 ms per decode
// window; a row that is not in the page cache is a disk read in the middle of the window (0.20-0.29 ms on new text, measured 25.12.2026).
//   FLE_PLE_WARM=1 (default)    a background thread reads the table into the page cache after the start (llama_fle_ple_warm), when enough RAM is available
//   FLE_PLE_ANSAGE=1 (default)  the rows are announced as soon as the tokens are known (llama_fle_ple_announce), and not at all while windows find them in RAM
//   FLE_PLE_SCHNELL=1 (default) set_input: the predecessors of consecutive tokens come from the ubatch instead of one map lookup each

// the rows of one token: ctx[0] = the token, ctx[s] = the token s positions back (EOS where the window is cut)
static inline void fle_ple_hash(const llama_hparams & hparams, const int64_t * ctx, int32_t * out) {
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    for (int64_t n = 2; n <= n_gram; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
        for (int64_t j = 1; j < n; ++j) {
            mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
        }
        const int64_t base = (n - 2) * per_gram;
        for (int64_t g = 0; g < per_gram; ++g) {
            const int64_t h_i = base + g;
            out[h_i] = (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
        }
    }
}

// the rows of the tokens tok[i0 .. i0 + n) of one text sequence, idx [n * ple_n_heads]; tok[0 .. i0) are the tokens before them. Same rule as set_input below
void fle_ple_rows_of(const llama_hparams & hparams, const llama_token * tok, int64_t i0, int64_t n, int32_t * idx);
void fle_ple_rows_of(const llama_hparams & hparams, const llama_token * tok, int64_t i0, int64_t n, int32_t * idx) {
    const int64_t n_gram = hparams.ple_ngram_size;
    const int64_t eos    = hparams.ple_eos_token_id;
    int64_t ctx[LLAMA_MAX_PLE_NGRAM] = {};
    for (int64_t i = 0; i < n; ++i) {
        ctx[0] = tok[i0 + i];
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            const int64_t p = i0 + i - s;
            const llama_token t = cut || p < 0 ? LLAMA_TOKEN_NULL : tok[p];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        fle_ple_hash(hparams, ctx, idx + i * (int64_t) hparams.ple_n_heads);
    }
}

static bool fle_ple_ansage_an() {
    static const bool an = [] { const char * e = std::getenv("FLE_PLE_ANSAGE"); return e == nullptr || std::atoi(e) != 0; }();
    return an;
}

// > 0: one of the last 64 decode windows waited for the disk
static std::atomic<int> g_fle_ple_kalt{64};

// the time a decode window spent on its host rows (fle-basalt-shadow.cpp): 4 to 8 us a row from RAM, one disk read is 70 us and more
void fle_ple_fenster_zeit(double ms, int n_rows);
void fle_ple_fenster_zeit(double ms, int n_rows) {
    if (ms > 0.02 + 0.01 * n_rows) {
        g_fle_ple_kalt.store(64, std::memory_order_relaxed);
    } else {
        const int k = g_fle_ple_kalt.load(std::memory_order_relaxed);
        if (k > 0) {
            g_fle_ple_kalt.store(k - 1, std::memory_order_relaxed);
        }
    }
}

// The C functions below are declared in common/speculative.h (FLE, not part of llama.h).
extern "C" {
LLAMA_API bool llama_fle_ple_kalt(void);
LLAMA_API void llama_fle_ple_announce(const struct llama_context * ctx, const llama_token * tok, int32_t n_prev, int32_t n_new);
LLAMA_API void llama_fle_ple_warm(const struct llama_model * model);
}

bool llama_fle_ple_kalt(void) {
    return fle_ple_ansage_an() && g_fle_ple_kalt.load(std::memory_order_relaxed) > 0;
}

// a hint only: the rows of tok[n_prev .. n_prev + n_new) will be read soon; tok[0 .. n_prev) are the tokens before them (at least the n-gram length, or the whole sequence)
void llama_fle_ple_announce(const struct llama_context * ctx, const llama_token * tok, int32_t n_prev, int32_t n_new) {
    if (ctx == nullptr || tok == nullptr || n_prev < 0 || n_new <= 0 || !llama_fle_ple_kalt()) {
        return;
    }
    const llama_model & model = *llama_get_model(ctx);
    const auto & hparams = model.hparams;
    if (model.arch != LLM_ARCH_QWEN4EXP || hparams.ple_n_heads == 0 || model.per_layer_tok_embd == nullptr || !model.can_prefetch.count(model.per_layer_tok_embd)) {
        return;
    }
    std::vector<int32_t> idx((size_t) n_new * hparams.ple_n_heads);
    fle_ple_rows_of(hparams, tok, n_prev, n_new, idx.data());
    llama_prefetch_rows(model.per_layer_tok_embd, idx.data(), idx.size());
}

#if defined(__linux__)
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22   // Linux 5.14
#endif

static uint64_t fle_ple_mem_available() {   // bytes, 0 = unknown
    std::ifstream f("/proc/meminfo");
    std::string k, u;
    uint64_t v = 0;
    while (f >> k >> v) {
        if (k == "MemAvailable:") {
            return v * 1024;
        }
        std::getline(f, u);
    }
    return 0;
}

// what the control groups (v2) of this process still allow, with the page cache they could give back; UINT64_MAX = no limit
static uint64_t fle_ple_cgroup_free() {
    std::ifstream f("/proc/self/cgroup");
    std::string z;
    uint64_t frei = UINT64_MAX;
    while (std::getline(f, z)) {
        if (z.rfind("0::/", 0) != 0) {
            continue;
        }
        // up to the root and including it: in a container "/" is the container's own group and carries its limit; on a host the root has no memory.max
        for (std::string p = z.substr(3);; p.resize(p.find_last_of('/'))) {
            std::ifstream m("/sys/fs/cgroup" + p + "/memory.max"), c("/sys/fs/cgroup" + p + "/memory.current");
            uint64_t lim = 0, cur = 0;
            if ((m >> lim) && (c >> cur)) {   // "max" is no number
                std::ifstream s("/sys/fs/cgroup" + p + "/memory.stat");
                std::string k;
                uint64_t v = 0;
                while (s >> k >> v) {
                    if (k == "inactive_file" || k == "active_file") {
                        cur -= std::min(cur, v);
                    }
                }
                frei = std::min(frei, lim > cur ? lim - cur : 0);
            }
            if (p.empty()) {
                break;
            }
        }
    }
    return frei;
}

// [beg, end) is one read-only mapping of a file: only then may its pages be dropped from the page table (in ordinary memory MADV_DONTNEED would clear them)
static bool fle_ple_is_file_map(uintptr_t beg, uintptr_t end) {
    std::ifstream f("/proc/self/maps");
    std::string z;
    while (std::getline(f, z)) {
        unsigned long long a = 0, b = 0, inode = 0;
        char rechte[8] = {};
        if (std::sscanf(z.c_str(), "%llx-%llx %7s %*x %*s %llu", &a, &b, rechte, &inode) == 4 && a <= beg && beg < b) {
            return end <= b && rechte[0] == 'r' && rechte[1] == '-' && inode != 0;
        }
    }
    return false;
}

struct fle_ple_warm_t {
    std::thread       th;
    std::atomic<bool> stop{false};

    ~fle_ple_warm_t() { ende(); }

    void ende() {
        stop = true;
        if (th.joinable()) {
            th.join();
        }
        stop = false;
    }

    // only madvise on the mapped range, no access of its own
    void lauf(uintptr_t beg, uintptr_t end) {
        syscall(SYS_ioprio_set, 1 /* IOPRIO_WHO_PROCESS */, 0 /* this thread */, 3 << 13 /* IOPRIO_CLASS_IDLE */);
        setpriority(PRIO_PROCESS, (id_t) syscall(SYS_gettid), 19);   // this thread only

        const size_t stueck = (size_t) 4 << 20, vorlauf = (size_t) 8 << 20;   // 32 to 64 reads of 128 KB under way: enough for the disk, and a row the decode needs does not wait behind more
        const size_t happen = (size_t) 128 << 10;   // one MADV_WILLNEED reads at most the larger of read_ahead_kb and max_sectors_kb (128 KB by default), the rest of a longer range is silently left out
        const auto t0 = std::chrono::steady_clock::now();
        uintptr_t angesagt = beg;
        for (uintptr_t a = beg; a < end; a += stueck) {
            if (stop) {
                return;
            }
            if (((a - beg) & (((size_t) 256 << 20) - 1)) == 0 && std::min(fle_ple_mem_available(), fle_ple_cgroup_free()) < ((uint64_t) 8 << 30)) {
                LLAMA_LOG_WARN("fle-ple-warm: less than 8 GiB of RAM available, stopped after %.1f of %.1f GiB\n", (a - beg) / 1073741824.0, (end - beg) / 1073741824.0);
                return;
            }
            for (; angesagt < end && angesagt < a + vorlauf; angesagt += happen) {   // a few reads under way at any time
                madvise((void *) angesagt, std::min<size_t>(happen, end - angesagt), MADV_WILLNEED);
            }
            // wait for the pages, then take them out of this process's page table again: they stay in the page cache, and the process does not look 38 GiB larger
            if (madvise((void *) a, std::min<size_t>(stueck, end - a), MADV_POPULATE_READ) == 0) {
                madvise((void *) a, std::min<size_t>(stueck, end - a), MADV_DONTNEED);
            } else {
                if (errno != EINVAL) {
                    return;   // the range is gone, or a read error: the rows are read on demand as before
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));   // an older kernel: the announcement alone, at most 4 GB/s
            }
        }
        // with the RAM full of other files' pages the kernel drops some of the new ones again: look once and read those pieces a second time
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        std::vector<unsigned char> da(stueck / page + 1);
        size_t fehlt = 0;
        for (uintptr_t a = beg; a < end; a += stueck) {
            if (stop) {
                return;
            }
            const size_t n = std::min<size_t>(stueck, end - a), np = (n + page - 1) / page;
            if (mincore((void *) a, n, da.data()) != 0) {
                break;
            }
            size_t weg = 0;
            for (size_t i = 0; i < np; ++i) {
                weg += (da[i] & 1) == 0;
            }
            if (weg == 0) {
                continue;
            }
            fehlt += weg;
            if (std::min(fle_ple_mem_available(), fle_ple_cgroup_free()) < (uint64_t) (end - beg) + ((uint64_t) 8 << 30)) {   // both count the page cache as available: below this the table no longer fits as a whole, a second reading only pushes out the first
                LLAMA_LOG_WARN("%s", "fle-ple-warm: the n-gram table no longer fits into the available RAM, a part of it stays on disk\n");
                return;
            }
            for (size_t o = 0; o < n; o += happen) {
                madvise((void *) (a + o), std::min<size_t>(happen, n - o), MADV_WILLNEED);
            }
            if (madvise((void *) a, n, MADV_POPULATE_READ) == 0) {
                madvise((void *) a, n, MADV_DONTNEED);
            } else if (errno != EINVAL) {
                return;   // the range is gone, or a read error
            }
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        LLAMA_LOG_INFO("fle-ple-warm: the n-gram table (%.1f GiB) was read into RAM in %.1f s (%.2f GiB found missing afterwards and read again)\n", (end - beg) / 1073741824.0, s, fehlt * page / 1073741824.0);
    }
};

static fle_ple_warm_t & fle_ple_warm_g() {
    static fle_ple_warm_t w;
    return w;
}
#endif

// model: read its n-gram table into the page cache in the background; nullptr: stop (before the model is freed)
void llama_fle_ple_warm(const struct llama_model * model) {
#if defined(__linux__)
    auto & w = fle_ple_warm_g();
    w.ende();
    const char * e = std::getenv("FLE_PLE_WARM");
    const int an = e != nullptr ? std::atoi(e) : 1;
    if (model == nullptr || an <= 0) {
        return;
    }
    const ggml_tensor * t = model->per_layer_tok_embd;
    if (t == nullptr || t->data == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer) || !model->can_prefetch.count(t)) {
        return;   // no table, or not a mapped one
    }
    const uint64_t bytes = ggml_nbytes(t);
    if (bytes < ((uint64_t) 64 << 20)) {
        return;
    }
    // the rest of the model that lives in host memory may be mapped too: the table must not push it out of the page cache
    uint64_t andere = 0;
    for (const auto & kv : model->tensors_by_name) {
        const ggml_tensor * o = kv.second;
        if (o != nullptr && o != t && o->data != nullptr && o->buffer != nullptr && ggml_backend_buffer_is_host(o->buffer)) {
            andere += ggml_nbytes(o);
        }
    }
    const uint64_t reserve = (uint64_t) 16 << 30, da = fle_ple_mem_available(), cg = fle_ple_cgroup_free();
    if (an == 1 && std::min(da, cg) < bytes + andere + reserve) {
        LLAMA_LOG_INFO("fle-ple-warm: the n-gram table (%.1f GiB) stays on disk: %.1f GiB of RAM available, %.1f wanted (FLE_PLE_WARM=2 reads it anyway)\n",
                bytes / 1073741824.0, std::min(da, cg) / 1073741824.0, (bytes + andere + reserve) / 1073741824.0);
        return;
    }
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const uintptr_t beg = (uintptr_t) t->data / page * page, end = ((uintptr_t) t->data + bytes + page - 1) / page * page;
    if (!fle_ple_is_file_map(beg, end)) {
        LLAMA_LOG_INFO("%s", "fle-ple-warm: the n-gram table is not mapped from its file, nothing to read ahead\n");
        return;
    }
    LLAMA_LOG_INFO("fle-ple-warm: reading the n-gram table (%.1f GiB) into RAM in the background (FLE_PLE_WARM=0 turns it off)\n", bytes / 1073741824.0);
    w.th = std::thread([&w, beg, end] { w.lauf(beg, end); });
#else
    (void) model;
#endif
}

// FLE_BASALT_PROMPT_VORAUS, declared in common/speculative.h; a no-op without the Basalt build
extern "C" LLAMA_API void llama_fle_prompt_next(const struct llama_context * ctx, const llama_token * tokens, int32_t n);
void llama_fle_prompt_next(const struct llama_context * ctx, const llama_token * tokens, int32_t n) {
#ifdef FLE_BASALT_DECODE
    if (fle_basalt_shadow_on()) {
        fle_basalt_prompt_next(ctx, tokens, n);
    }
#else
    (void) ctx; (void) tokens; (void) n;
#endif
}

// FLE_CKPT_ASYNC, declared in tools/server/server-fle-ckpt.h; without the Basalt build 0 = "not done"
extern "C" LLAMA_API size_t llama_fle_state_seq_get_async(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags);
extern "C" LLAMA_API void   llama_fle_state_wait(void);
size_t llama_fle_state_seq_get_async(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
#ifdef FLE_BASALT_DECODE
    if (ctx != nullptr && fle_basalt_shadow_on()) {
        return fle_basalt_state_async(*ctx, dst, size, seq_id, flags);
    }
#else
    (void) ctx; (void) dst; (void) size; (void) seq_id; (void) flags;
#endif
    return 0;
}
void llama_fle_state_wait(void) {
#ifdef FLE_BASALT_DECODE
    fle_basalt_state_wait();
#endif
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;
    bool fle_stub_input() const override { return true; }   // the PLE rows go to Basalt (fle_basalt_note_ple_rows)

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]
    bool fle_note_only = false;     // lean stub graph: rows is not part of the graph, the ids only go to Basalt

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);
    std::vector<int64_t> ctx(n_gram);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    // FLE_PLE_SCHNELL: consecutive tokens of one sequence are their own predecessors, only the first n_prev rows need the cells
    static const bool fle_schnell = [] { const char * e = std::getenv("FLE_PLE_SCHNELL"); return e == nullptr || std::atoi(e) != 0; }();
    bool fle_lauf = fle_schnell && ubatch->token != nullptr && !ubatch->is_mixed() && n_tokens > n_prev;
    for (int64_t i = 1; fle_lauf && i < n_tokens; ++i) {
        fle_lauf = ubatch->pos[i] == ubatch->pos[0] + (llama_pos) i && ubatch->seq_id[i][0] == ubatch->seq_id[0][0];
    }
    if (fle_lauf) {
        llama_ubatch kopf = *ubatch;
        kopf.n_tokens = (uint32_t) n_prev;
        mctx->get_prev_tokens(kopf, n_prev, prev);
        prev.resize(n_tokens*n_prev);
        for (int64_t i = n_prev; i < n_tokens; ++i) {
            for (int64_t j = 0; j < n_prev; ++j) {
                prev[i*n_prev + j] = ubatch->token[i - n_prev + j];
            }
        }
    } else {
        mctx->get_prev_tokens(*ubatch, n_prev, prev);
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        fle_ple_hash(hparams, ctx.data(), idx.data() + i * n_heads);
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        // FLE_PLE_PREFETCH: 0 never, 1 always; unset: not for ubatches fle-basalt's prompt chain computes (FLE_BASALT_PROMPT=2, > 8 rows) - the chain
        // reads the rows on its own threads and FLE's graph does not run (zt3 21.12.2026: set_inputs 3.70 -> 0.26 ms per 1k rows, the chain unchanged)
        static const int pf_mode = std::getenv("FLE_PLE_PREFETCH") != nullptr ? std::atoi(std::getenv("FLE_PLE_PREFETCH")) : -1;
        static const bool chain_env = std::getenv("FLE_BASALT_PROMPT") != nullptr && std::string(std::getenv("FLE_BASALT_PROMPT")) == "2";
        bool pf_off = pf_mode == 0;
#ifdef FLE_BASALT_DECODE
        if (pf_mode < 0 && chain_env && n_tokens > 8 && fle_basalt_shadow_on()) { pf_off = true; }
        // FLE_PLE_ANSAGE: a decode window whose predecessors found every row in RAM needs no madvise per row
        if (pf_mode < 0 && n_tokens <= 8 && fle_ple_ansage_an() && !llama_fle_ple_kalt() && fle_basalt_shadow_on()) { pf_off = true; }
#else
        (void) chain_env;
#endif
        const bool prefetch = !pf_off && model.can_prefetch.count(ple);
        if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

#ifdef FLE_BASALT_DECODE
    if (fle_basalt_shadow_on()) { fle_basalt_note_ple_rows(idx.data(), idx.size()); }   // S2a: the shadow rebuilds the PLE row from these rows
#endif
#line 1792
    if (fle_note_only) {
        return;
    }
    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// FLE_GRAPH_STUB_LEAN: the PLE input without a graph behind it
static llm_graph_input_ptr fle_ple_note_input(ggml_context * ctx0, const llama_model & model, const llama_memory_hybrid_idx_context * mctx, int64_t n_tokens) {
    auto inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx->get_attn());
    inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) model.hparams.ple_n_heads * n_tokens);
    inp->fle_note_only = true;
    return inp;
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs, nullptr, true)).first; // FLE_RS_VIEW
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;

    ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
    ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
    ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
    ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
    ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
    y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
    ggml_tensor * conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}

#ifdef FLE_BASALT_DECODE
// V2c (Marble): FLE's draft shortlist head for Basalt's draft step, in place (device tensors; false without a shortlist or when it lives on the host)
bool fle_mtp_vocab_device(const void ** w, const int32_t ** ids, int64_t * n, int * type) {
    const auto & st = fle_mtp_vocab();
    if (st.off || st.w_sub == nullptr || st.ids == nullptr || st.buf == nullptr || ggml_backend_buffer_is_host(st.buf) ||
        (st.w_sub->type != GGML_TYPE_Q8_0 && st.w_sub->type != GGML_TYPE_Q4_K && st.w_sub->type != GGML_TYPE_Q5_K && st.w_sub->type != GGML_TYPE_Q6_K)) {
        return false;
    }
    *w   = st.w_sub->data;
    *type = (int) st.w_sub->type;
    *ids = (const int32_t *) st.ids->data;
    *n   = st.ids->ne[0];
    return true;
}
#endif
