#include "fle-fit-report.h"

#include "common.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <string>
#include <vector>

// How the numbers come about (calibrated on Tess, qwen4exp, RTX PRO 4500 32 GB, 08.12.2026):
//   weights      sum of the tensor sizes in the header; token embeddings (and tensors an override pattern puts on the host)
//                stay in host memory
//   KV           attention layers x kv heads x (key + value length) x type size, per token; recurrent layers have none
//   indexer      qwen4exp: attention layers x indexer heads x key length bytes per token (measured 1/4 of the KV)
//   states       recurrent layers: ssm rank x state^2 x 4 B plus the conv state, fixed per sequence
//   compute      qwen4exp (indexer): 107 MiB + 3.58 KiB x ctx at ub 1024, linear in ub; otherwise a rough 1.3 x the activation
//                size, independent of the context (flash attention)
//   CUDA context 302 MiB
// 64k without MTP: estimate 24 686 vs 24 684 MiB measured; 256k: 30 186 vs 30 188; 192k with MTP: within 0.4 %.
// Other architectures are estimates (MLA, sliding windows and multi-GPU splits are not modelled).

namespace {

constexpr double MIB = 1024.0 * 1024.0;

// the list carries a {nullptr, nullptr} terminator (and padding), so empty() says nothing
bool has_override(const std::vector<llama_model_tensor_buft_override> & v) {
    for (const auto & o : v) {
        if (o.pattern != nullptr) {
            return true;
        }
    }
    return false;
}

struct hdr {
    bool        ok = false;
    std::string path;
    std::string arch;
    std::vector<std::pair<std::string, uint64_t>> tensors;
    double n_layer_all = 0, nextn = 0, n_embd = 0, n_head = 0, ctx_train = 0, n_vocab = 0;
    double expert_used = 0, ff = 0, ff_exp = 0, ff_shexp = 0, key_len = 0, val_len = 0, kv_lora = 0, rope_dim = 0;
    double idx_key_len = 0, idx_heads = 0, conv_kernel = 0, ssm_state = 0, ssm_inner = 0, ssm_groups = 0, ssm_rank = 0, interval = 0;
    std::vector<double> kv_heads;
    std::vector<double> recurrent;

    double n_layer() const { return n_layer_all - nextn; }
};

bool num_at(const gguf_context * g, int64_t id, double & out) {
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT8:   out = gguf_get_val_u8(g, id);   return true;
        case GGUF_TYPE_INT8:    out = gguf_get_val_i8(g, id);   return true;
        case GGUF_TYPE_UINT16:  out = gguf_get_val_u16(g, id);  return true;
        case GGUF_TYPE_INT16:   out = gguf_get_val_i16(g, id);  return true;
        case GGUF_TYPE_UINT32:  out = gguf_get_val_u32(g, id);  return true;
        case GGUF_TYPE_INT32:   out = gguf_get_val_i32(g, id);  return true;
        case GGUF_TYPE_UINT64:  out = (double) gguf_get_val_u64(g, id); return true;
        case GGUF_TYPE_INT64:   out = (double) gguf_get_val_i64(g, id); return true;
        case GGUF_TYPE_FLOAT32: out = gguf_get_val_f32(g, id);  return true;
        case GGUF_TYPE_BOOL:    out = gguf_get_val_bool(g, id); return true;
        default: return false;
    }
}

double get_num(const gguf_context * g, const std::string & key, double def = 0) {
    const int64_t id = gguf_find_key(g, key.c_str());
    double        v  = def;
    if (id >= 0 && num_at(g, id, v)) {
        return v;
    }
    return def;
}

std::vector<double> get_arr(const gguf_context * g, const std::string & key) {
    std::vector<double> out;
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) {
        return out;
    }
    if (gguf_get_kv_type(g, id) != GGUF_TYPE_ARRAY) {
        double v;
        if (num_at(g, id, v)) {
            out.push_back(v);
        }
        return out;
    }
    const size_t n = gguf_get_arr_n(g, id);
    const void * d = gguf_get_arr_data(g, id);
    switch (gguf_get_arr_type(g, id)) {
        case GGUF_TYPE_UINT32: for (size_t i = 0; i < n; i++) out.push_back(((const uint32_t *) d)[i]); break;
        case GGUF_TYPE_INT32:  for (size_t i = 0; i < n; i++) out.push_back(((const int32_t *) d)[i]);  break;
        case GGUF_TYPE_UINT64: for (size_t i = 0; i < n; i++) out.push_back((double) ((const uint64_t *) d)[i]); break;
        case GGUF_TYPE_INT64:  for (size_t i = 0; i < n; i++) out.push_back((double) ((const int64_t *) d)[i]);  break;
        case GGUF_TYPE_UINT8:  for (size_t i = 0; i < n; i++) out.push_back(((const uint8_t *) d)[i]); break;
        case GGUF_TYPE_INT8:   for (size_t i = 0; i < n; i++) out.push_back(((const int8_t *) d)[i]);  break;
        case GGUF_TYPE_BOOL:   for (size_t i = 0; i < n; i++) out.push_back(((const int8_t *) d)[i] != 0); break;
        default: break;
    }
    return out;
}

hdr read_hdr(const std::string & path) {
    hdr h;
    h.path = path;
    gguf_init_params ip = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (!g) {
        return h;
    }
    const int64_t ia = gguf_find_key(g, "general.architecture");
    if (ia < 0) {
        gguf_free(g);
        return h;
    }
    h.arch = gguf_get_val_str(g, ia);
    const std::string a = h.arch + ".";
    h.n_layer_all = get_num(g, a + "block_count");
    h.nextn       = get_num(g, a + "nextn_predict_layers");
    h.n_embd      = get_num(g, a + "embedding_length");
    h.n_head      = get_num(g, a + "attention.head_count");
    h.ctx_train   = get_num(g, a + "context_length");
    h.expert_used = get_num(g, a + "expert_used_count");
    h.ff          = get_num(g, a + "feed_forward_length");
    h.ff_exp      = get_num(g, a + "expert_feed_forward_length");
    h.ff_shexp    = get_num(g, a + "expert_shared_feed_forward_length");
    h.key_len     = get_num(g, a + "attention.key_length");
    h.val_len     = get_num(g, a + "attention.value_length");
    h.kv_lora     = get_num(g, a + "attention.kv_lora_rank");
    h.rope_dim    = get_num(g, a + "rope.dimension_count");
    h.idx_key_len = get_num(g, a + "attention.indexer.key_length");
    h.idx_heads   = get_num(g, a + "attention.indexer.head_count");
    h.conv_kernel = get_num(g, a + "ssm.conv_kernel");
    h.ssm_state   = get_num(g, a + "ssm.state_size");
    h.ssm_inner   = get_num(g, a + "ssm.inner_size");
    h.ssm_groups  = get_num(g, a + "ssm.group_count");
    h.ssm_rank    = get_num(g, a + "ssm.time_step_rank");
    h.interval    = get_num(g, a + "full_attention_interval");
    h.kv_heads    = get_arr(g, a + "attention.head_count_kv");
    h.recurrent   = get_arr(g, a + "attention.recurrent_layers");
    const int64_t it = gguf_find_key(g, "tokenizer.ggml.tokens");
    h.n_vocab = it >= 0 ? (double) gguf_get_arr_n(g, it) : 0;
    if (h.key_len <= 0 && h.n_head > 0) {
        h.key_len = h.n_embd / h.n_head;
    }
    if (h.val_len <= 0) {
        h.val_len = h.key_len;
    }
    const int64_t nt = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < nt; i++) {
        h.tensors.push_back({ gguf_get_tensor_name(g, i), (uint64_t) gguf_get_tensor_size(g, i) });
    }
    gguf_free(g);
    h.ok = true;
    return h;
}

bool is_attn(const hdr & h, int il) {
    if (!h.recurrent.empty()) {
        return (size_t) il < h.recurrent.size() ? h.recurrent[il] == 0 : true;
    }
    if (h.interval > 0) {
        return ((il + 1) % (int) h.interval) == 0;
    }
    return true;
}

double heads_kv(const hdr & h, int il) {
    if (h.kv_heads.empty()) {
        return h.n_head;
    }
    return (size_t) il < h.kv_heads.size() ? h.kv_heads[il] : h.kv_heads[0];
}

double type_bytes(ggml_type t) {
    return (double) ggml_type_size(t) / (double) ggml_blck_size(t);
}

int tensor_layer(const std::string & n) {
    if (n.rfind("blk.", 0) != 0) {
        return -1;
    }
    return atoi(n.c_str() + 4);
}

struct parts {
    double on_gpu   = 0; // MiB
    double on_host  = 0; // MiB, in RAM (mmap)
    double tok_embd = 0;
};

// split the tensors into device and host memory
parts weights_split(const hdr & h, const common_params & p, int n_layer_for_ngl, const std::vector<llama_model_tensor_buft_override> & ov) {
    parts r;
    const int ngl = p.n_gpu_layers;
    for (const auto & t : h.tensors) {
        const double mib = (double) t.second / MIB;
        bool host = false;
        if (t.first.find("token_embd") != std::string::npos) {
            host = true;
            r.tok_embd += mib;
        }
        for (const auto & o : ov) {
            if (o.pattern && o.buft && ggml_backend_buft_is_host(o.buft)) {
                try {
                    if (std::regex_search(t.first, std::regex(o.pattern))) {
                        host = true;
                    }
                } catch (const std::regex_error &) {
                }
            }
        }
        if (!host && ngl >= 0) {
            const int il = tensor_layer(t.first);
            if (ngl == 0) {
                host = true;
            } else if (il >= 0 && il < n_layer_for_ngl - ngl) {
                host = true;
            }
        }
        (host ? r.on_host : r.on_gpu) += mib;
    }
    return r;
}

struct kv_info {
    int    n_attn      = 0;
    int    n_recr      = 0;
    double kv_tok      = 0; // bytes per token
    double idx_tok     = 0; // bytes per token
    double states_mib  = 0; // fixed
    bool   mla         = false;
};

kv_info kv_of(const hdr & h, ggml_type tk, ggml_type tv, int first_layer, int last_layer) {
    kv_info k;
    const double bk = type_bytes(tk);
    const double bv = type_bytes(tv);
    for (int il = first_layer; il < last_layer; il++) {
        if (is_attn(h, il)) {
            k.n_attn++;
            if (h.kv_lora > 0) {
                k.mla = true;
                k.kv_tok += (h.kv_lora + h.rope_dim) * bk;
            } else {
                k.kv_tok += heads_kv(h, il) * (h.key_len * bk + h.val_len * bv);
            }
            if (h.idx_key_len > 0) {
                k.idx_tok += (h.idx_heads > 0 ? h.idx_heads : 1) * h.idx_key_len; // calibrated on Tess: 512 B per layer and token
            }
        } else {
            k.n_recr++;
        }
    }
    if (k.n_recr > 0 && h.ssm_state > 0) {
        const double s = h.ssm_rank * h.ssm_state * h.ssm_state * 4.0;
        const double c = (h.conv_kernel > 0 ? h.conv_kernel - 1 : 0) * (h.ssm_inner + 2.0 * h.ssm_groups * h.ssm_state) * 4.0;
        k.states_mib = k.n_recr * (s + c * 2.2) / MIB; // the conv state is kept for the replay copies too (measured 6.56 vs 2.95 MiB)
    }
    return k;
}

// compute buffer: fixed part and the part that grows with the context, MiB at ub
void compute_of(const hdr & h, int ub, double & base, double & per_tok) {
    const double ffn = std::max(h.ff, h.expert_used * h.ff_exp + h.ff_shexp);
    base    = 1.3 * ub * (24.0 * h.n_embd + 8.0 * ffn) / MIB;
    per_tok = 0;
    if (h.idx_key_len > 0) {
        base    = 107.0 * ub / 1024.0 * (h.n_embd > 0 ? h.n_embd / 2048.0 : 1.0);
        per_tok = 0.003578 * ub / 1024.0;
    }
}

bool free_vram(double & mib, std::string & name) {
    if (const char * e = getenv("FLE_FIT_VRAM_MIB")) {
        mib  = atof(e);
        name = "FLE_FIT_VRAM_MIB";
        return mib > 0;
    }
#if !defined(_WIN32)
    int idx = 0;
    if (const char * v = getenv("CUDA_VISIBLE_DEVICES")) {
        if (*v >= '0' && *v <= '9') {
            idx = atoi(v);
        }
    }
    FILE * f = popen("nvidia-smi --query-gpu=name,memory.free --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!f) {
        return false;
    }
    char line[512];
    int  i = 0;
    bool ok = false;
    while (fgets(line, sizeof(line), f)) {
        if (i++ == idx) {
            char * c = strrchr(line, ',');
            if (c) {
                mib  = atof(c + 1);
                *c   = 0;
                name = std::string("GPU ") + std::to_string(idx) + " " + line + " (nvidia-smi)";
                ok   = mib > 0;
            }
        }
    }
    pclose(f);
    return ok;
#else
    return false;
#endif
}

std::string kind_of(const common_params & p) {
    for (auto t : p.speculative.types) {
        if (t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP) return "MTP";
        if (t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) return "DFlash";
        if (t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) return "DSpark";
        if (t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) return "DFlash2";
        if (t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR) return "LiliCorr";
        if (t == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3) return "Eagle3";
        if (t == COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE) return "draft model";
    }
    return "";
}

} // namespace

int fle_fit_report(const common_params & p) {
    const std::string mpath = p.model.path;
    if (mpath.empty()) {
        fprintf(stderr, "--fit-report: no model given (-m FILE or --recipe NAME)\n");
        return 1;
    }
    const hdr m = read_hdr(mpath);
    if (!m.ok) {
        fprintf(stderr, "--fit-report: cannot read the GGUF header of %s\n", mpath.c_str());
        return 1;
    }

    const int      ub        = p.n_ubatch > 0 ? p.n_ubatch : 512;
    const double   ctx_train = m.ctx_train > 0 ? m.ctx_train : 4096;
    const bool     ctx_set   = p.n_ctx > 0;
    const double   ctx       = ctx_set ? p.n_ctx : ctx_train;
    const int      n_seq     = std::max(1, p.n_parallel);
    const double   margin    = p.fit_params_target.empty() ? 1024.0 : (double) p.fit_params_target[0] / MIB;
    const double   cuda_ctx  = 302.0;

    const int n_layer = (int) m.n_layer();
    kv_info   kv      = kv_of(m, p.cache_type_k, p.cache_type_v, 0, n_layer);
    // layers that are not offloaded keep their KV in host memory (--no-kv-offload keeps all of it there)
    double kv_gpu_frac = 1.0;
    if (p.no_kv_offload || p.n_gpu_layers == 0) {
        kv_gpu_frac = 0.0;
    } else if (p.n_gpu_layers > 0 && p.n_gpu_layers < n_layer) {
        kv_gpu_frac = (double) p.n_gpu_layers / n_layer;
    }

    const parts w = weights_split(m, p, n_layer, p.tensor_buft_overrides);

    // the draft head
    const std::string kind = kind_of(p);
    hdr               d;
    parts             dw;
    kv_info           dkv;
    bool              have_draft = false;
    bool              d_mtp      = false;
    int               d_ctx_n    = 1;
    if (!p.speculative.draft.mparams.path.empty() && !kind.empty()) {
        d = read_hdr(p.speculative.draft.mparams.path);
        if (!d.ok) {
            fprintf(stderr, "--fit-report: cannot read the draft header %s (left out)\n", p.speculative.draft.mparams.path.c_str());
        } else {
            have_draft = true;
            d_mtp      = kind == "MTP" && d.arch == m.arch && d.nextn > 0;
            dw         = weights_split(d, p, (int) d.n_layer_all, p.speculative.draft.tensor_buft_overrides);
            const ggml_type dk = p.speculative.draft.cache_type_k;
            const ggml_type dv = p.speculative.draft.cache_type_v;
            if (d_mtp) {
                // the MTP block is the layers behind the main model's, its KV (and indexer) is sized like one more layer
                dkv     = kv_of(m, dk, dv, n_layer, n_layer + (int) d.nextn);
                if (dkv.n_attn == 0) { // the main header does not describe the extra block: take an attention layer's size
                    kv_info one = kv_of(m, dk, dv, 0, n_layer);
                    if (one.n_attn > 0) {
                        dkv.n_attn  = (int) d.nextn;
                        dkv.kv_tok  = one.kv_tok / one.n_attn * d.nextn;
                        dkv.idx_tok = one.idx_tok / one.n_attn * d.nextn;
                    }
                }
                d_ctx_n = 2;
            } else {
                dkv = kv_of(d, dk, dv, 0, (int) d.n_layer_all);
            }
        }
    }

    auto compute_total = [&](int u, double c, double * base_out = nullptr, double * tok_out = nullptr) {
        double b, t;
        compute_of(m, u, b, t);
        double base = b, tok = t;
        if (have_draft) {
            double db, dt;
            compute_of(d_mtp ? m : d, u, db, dt);
            base += d_ctx_n * db * (d_mtp ? 0.99 : 1.0);
            tok  += d_ctx_n * dt * (d_mtp ? 0.99 : 1.0);
        }
        if (base_out) *base_out = base;
        if (tok_out)  *tok_out  = tok;
        return base + tok * c;
    };

    const double kv_tok_mib  = (kv.kv_tok + kv.idx_tok) * kv_gpu_frac / MIB;
    const double dkv_tok_mib = have_draft ? (dkv.kv_tok + dkv.idx_tok) / MIB : 0.0;
    const double states      = kv.states_mib * n_seq;
    double mm_mib = 0;
    if (!p.mmproj.path.empty() && !p.no_mmproj && p.mmproj_use_gpu) {
        const hdr mm = read_hdr(p.mmproj.path);
        if (mm.ok) {
            for (const auto & t : mm.tensors) {
                mm_mib += (double) t.second / MIB;
            }
        } else {
            FILE * f = fopen(p.mmproj.path.c_str(), "rb");
            if (f) {
                fseek(f, 0, SEEK_END);
                mm_mib = (double) ftell(f) / MIB;
                fclose(f);
            }
        }
    }

    auto total_at = [&](int u, double c) {
        return w.on_gpu + (have_draft ? dw.on_gpu : 0.0) + mm_mib + states + cuda_ctx + (kv_tok_mib + dkv_tok_mib) * c + compute_total(u, c);
    };

    double ram_host = w.on_host + (have_draft ? dw.on_host : 0.0);
    double ram_kv   = (kv.kv_tok + kv.idx_tok) * (1.0 - kv_gpu_frac) * ctx / MIB;
    double extra_files = 0;
    for (size_t i = 0; i < p.model.shards.size(); i++) {
        FILE * f = fopen(p.model.shards[i].c_str(), "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            extra_files += (double) ftell(f) / MIB;
            fclose(f);
        }
    }

    double free_mib = 0;
    std::string dev;
    const bool have_free = free_vram(free_mib, dev);

    printf("FLE fit report (GGUF headers only: no weights are read, no GPU is touched)\n");
    printf("  model     %s\n", mpath.c_str());
    printf("            arch %s, %d layers (%d attention, %d recurrent), trained for %.0f tokens\n", m.arch.c_str(), n_layer, kv.n_attn,
           kv.n_recr, ctx_train);
    printf("  settings  ctx %.0f%s, ub %d, KV %s/%s, parallel %d, ngl %d%s%s\n", ctx, ctx_set ? "" : " (model default, no -c given)", ub,
           ggml_type_name(p.cache_type_k), ggml_type_name(p.cache_type_v), n_seq, p.n_gpu_layers,
           p.n_gpu_layers < 0 ? " (all)" : "", has_override(p.tensor_buft_overrides) ? ", tensor overrides" : "");
    if (have_draft) {
        printf("  draft     %s (%s) %s\n", kind.c_str(), d_mtp ? "MTP block of the main arch" : d.arch.c_str(), p.speculative.draft.mparams.path.c_str());
    }
    if (have_free) {
        printf("  device    %s, %.0f MiB free, margin (--fit-target) %.0f MiB\n", dev.c_str(), free_mib, margin);
    } else {
        printf("  device    free VRAM unknown (no nvidia-smi): set FLE_FIT_VRAM_MIB, margin (--fit-target) %.0f MiB\n", margin);
    }
    printf("\n  %-34s %10s\n", "on the device", "MiB");
    double base_c = 0, tok_c = 0;
    compute_total(ub, ctx, &base_c, &tok_c);
    printf("  %-34s %10.0f\n", "weights", w.on_gpu);
    if (have_draft) {
        printf("  %-34s %10.0f\n", "draft head weights", dw.on_gpu);
    }
    if (mm_mib > 0) {
        printf("  %-34s %10.0f\n", "vision projector weights", mm_mib);
    }
    printf("  %-34s %10.0f\n", kv.idx_tok > 0 ? "KV cache + indexer" : "KV cache", (kv.kv_tok + kv.idx_tok) * kv_gpu_frac * ctx / MIB);
    if (have_draft) {
        printf("  %-34s %10.0f\n", "draft head KV", dkv_tok_mib * ctx);
    }
    if (states > 0) {
        printf("  %-34s %10.0f\n", "recurrent states", states);
    }
    printf("  %-34s %10.0f\n", have_draft ? "compute buffers (incl. draft)" : "compute buffers", base_c + tok_c * ctx);
    printf("  %-34s %10.0f\n", "backend context", cuda_ctx);
    const double total = total_at(ub, ctx);
    printf("  %-34s %10.0f\n", "total", total);
    printf("\n  in host memory: weights %.0f MiB (token embeddings%s), other files %.0f MiB (mmap, read from disk), KV %.0f MiB\n", ram_host,
           has_override(p.tensor_buft_overrides) ? " and overrides" : "", extra_files, ram_kv);
    if (kv.mla) {
        printf("  note      MLA attention: KV size is an estimate\n");
    }
    if (m.kv_lora == 0 && kv.n_attn == 0) {
        printf("  note      no attention layer found in the header: KV estimate is zero\n");
    }
    if (mm_mib > 0) {
        printf("  note      image encoding needs a compute buffer on top (not modelled, typically 0.5 to 1 GiB)\n");
    }

    bool fits = true;
    if (have_free) {
        const double avail = free_mib - margin;
        fits = total <= avail;
        printf("\n  %s: %.0f MiB needed, %.0f MiB available (free %.0f - margin %.0f), %s %.0f MiB\n", fits ? "FITS" : "DOES NOT FIT", total,
               avail, free_mib, margin, fits ? "headroom" : "short by", std::fabs(avail - total));

        const int ubs[] = { 4096, 2048, 1024, 512, 256, 128 };
        printf("\n  largest context per micro batch (same other settings):\n");
        double want       = ctx;
        int    best_ub    = 0;
        double fallback   = 0;
        int    fallback_u = 0;
        for (int u : ubs) {
            double b, t;
            compute_total(u, 0, &b, &t);
            const double fixed = w.on_gpu + (have_draft ? dw.on_gpu : 0.0) + mm_mib + states + cuda_ctx + b;
            const double per   = kv_tok_mib + dkv_tok_mib + t;
            double       cmax  = per > 0 ? (avail - fixed) / per : ctx_train;
            cmax               = std::min(cmax, ctx_train);
            cmax               = std::floor(std::max(0.0, cmax) / 1024.0) * 1024.0;
            printf("    -ub %-5d  -c %.0f%s\n", u, cmax, cmax >= ctx_train ? " (the model's limit)" : "");
            if (!best_ub && cmax >= want) {
                best_ub = u;
            }
            if (u == 512 || (!fallback_u && cmax > 0 && u <= 512)) {
                fallback   = cmax;
                fallback_u = u;
            }
        }
        if (best_ub) {
            printf("\n  suggestion: -c %.0f -ub %d (the largest micro batch that keeps the context)\n", want, best_ub);
        } else if (fallback > 0) {
            printf("\n  suggestion: -c %.0f -ub %d (the requested context does not fit at any micro batch)\n", fallback, fallback_u);
        } else {
            printf("\n  suggestion: nothing fits on this device with these weights; offload layers (-ngl, --cpu-moe) or use a smaller quant\n");
        }
        printf("fit-report: %s total_mib=%.0f free_mib=%.0f ctx=%.0f ub=%d\n", fits ? "fits" : "no-fit", total, free_mib, ctx, ub);
    } else {
        printf("\n  total %.0f MiB; compare it with your free VRAM\n", total);
    }
    return fits ? 0 : 2;
}
