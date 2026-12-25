#pragma once

// Loader of libfle-basalt.so (Basalt's Qwen4 decode kernels, M2d).  Compiled only with FLE_BASALT_DECODE=ON; with the
// option off this header is empty and no source of FLE refers to it.
//
// FLE_BASALT=1: dlopen("libfle-basalt.so"), resolve the symbols of include/fle_basalt.h, run the self-test, log one line.
// The library missing or failing is not an error: the message says so and FLE keeps the ggml path.
// Step S0: no hook in the graph yet (that is S2).

#ifdef FLE_BASALT_DECODE

#include "fle_basalt.h"

struct fle_basalt_api {
    void *                    handle    = nullptr;
    fle_basalt_api_version_t  api_version = nullptr;
    fle_basalt_version_t      version   = nullptr;
    fle_basalt_selftest_t     selftest  = nullptr;
    fle_basalt_init_t         init      = nullptr;
    fle_basalt_shutdown_t     shutdown  = nullptr;
    fle_basalt_window_t       window    = nullptr;
    fle_basalt_commit_t       commit    = nullptr;
    fle_basalt_handover_t     handover_in  = nullptr;
    fle_basalt_handover_t     handover_out = nullptr;
    fle_basalt_invalidate_t   invalidate = nullptr;
    // S2a (shadow mode); mem_info / last_error are optional
    fle_basalt_shadow_handover_t shadow_handover = nullptr;
    fle_basalt_shadow_step_t     shadow_step     = nullptr;
    fle_basalt_shadow_stats_t    shadow_stats    = nullptr;
    fle_basalt_check_handover_t  check_handover  = nullptr;
    // S2b (replace mode)
    fle_basalt_replace_step_t      replace_step      = nullptr;
    fle_basalt_replace_writeback_t replace_writeback = nullptr;
    // S4 (windows)
    fle_basalt_window_run_t        window_run        = nullptr;
    fle_basalt_window_commit_t     window_commit     = nullptr;
    fle_basalt_state_digest_t      state_digest      = nullptr;
    fle_basalt_prompt_run_t        prompt_run        = nullptr;   // prefill stage 1b (API 10)
    fle_basalt_mtp_prompt_t        mtp_prompt        = nullptr;   // prefill: draft-context prompt ubatches (API 10)
    // V2 (Marble): the MTP draft layer
    int (*mtp_init)(fle_basalt_ctx *, const fle_basalt_model_ptrs *) = nullptr;
    int (*mtp_shadow_step)(fle_basalt_ctx *, fle_basalt_mtp_shadow_args *) = nullptr;
    int (*mtp_vocab_add)(fle_basalt_ctx *, const int32_t *, int32_t) = nullptr;
    int (*mtp_vocab)(fle_basalt_ctx *, const void *, const int32_t *, int32_t, int32_t) = nullptr;   // V2c
    int (*mtp_catchup)(fle_basalt_ctx *, const fle_basalt_mtp_rows_args *) = nullptr;
    int (*mtp_step)(fle_basalt_ctx *, const fle_basalt_mtp_rows_args *) = nullptr;
    int                       (*mem_info)(int, uint64_t *, uint64_t *) = nullptr;
    fle_basalt_last_error_t      last_error      = nullptr;
    bool                      selftest_ok = false;
};

// Loads once (thread-safe) when FLE_BASALT=1; returns nullptr when the switch is off, the library is missing or the
// self-test failed.  FLE_BASALT_LIB names the library file, FLE_BASALT_GPU the device of the self-test (default 0).
const fle_basalt_api * fle_basalt_get();
// FLE_BASALT set after libllama was loaded (--recipe [run.env]): load now, once, if it is on and nothing is loaded (llama_fle_env_changed)
void fle_basalt_env_changed();

// S2a shadow mode (FLE_BASALT=schatten), src/fle-basalt-shadow.cpp.  The hooks in llama_context::process_ubatch and in the PLE input are
// `if (fle_basalt_shadow_on())`: one static bool test when the shadow is off.
struct llama_context;
struct llama_ubatch;
class  llm_graph_result;
class  llama_memory_hybrid_idx;

// Modes: FLE_BASALT=schatten (S2a: Basalt recomputes and is compared), FLE_BASALT=1 (S2b: Basalt replaces FLE's graph for T = 1 decode steps), or only
// FLE_BASALT_DUMP_STATE=prefix (no Basalt: dumps the recurrent cells at every state_write, for the comparison of the write-back).
bool fle_basalt_hooks_requested();
inline bool fle_basalt_shadow_on() {   // "the hooks are active" (name kept from S2a)
    static const bool on = fle_basalt_hooks_requested();
    return on;
}
// before the memory is applied: S2a hand-over (shadow) / S2b hand-over or write-back; returns true when Basalt replaces this ubatch (replace mode, n_tokens == 1)
bool fle_basalt_shadow_pre (llama_context & lctx, const llama_ubatch & ubatch);
// after the graph is built and its inputs are set, instead of graph_compute: true = Basalt computed the step (the logits are in the graph's logits tensor)
bool fle_basalt_replace_run(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res);
// before FLE's memory is changed or read as a whole (seq_rm, clear, seq_cp, seq_keep, seq_add, seq_div, state_read, state_write): lazy write-back, ownership back to FLE
// S4: seq_rm carries its range (kind FLE_BASALT_EV_SEQ_RM): a cut inside an open window or behind the last position keeps the ownership
void fle_basalt_memory_event(const llama_memory_hybrid_idx * mem, int kind, int seq_id = -1, int p0 = 0, int p1 = -1);
enum { FLE_BASALT_EV_CHANGE = 0, FLE_BASALT_EV_STATE_WRITE = 1, FLE_BASALT_EV_SEQ_RM = 2 };
void fle_basalt_shadow_post(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res);  // after FLE's graph: Basalt's step and the comparison
void fle_basalt_note_ple_rows(const int32_t * idx, size_t n);                                           // the PLE rows set_input gathered for this ubatch
// V2b (Marble): MTP draft shadow (FLE_BASALT_MTP=schatten with FLE_BASALT=1): graph_mtp names its input h rows "fle_mtp_h_in" and keeps them as an output
bool fle_basalt_mtp_shadow_on();
// V2c (Marble): FLE_BASALT_MTP=1 (with FLE_BASALT=1, -ctkd q8_0 -ctvd q8_0): the draft context's decode ubatches on Basalt's kernels (catch-up rows and draft steps)
bool fle_basalt_mtp_on();
// graph_mtp names its input h rows "fle_mtp_h_in" (shadow or V2c)
bool fle_basalt_mtp_name_h();
// V2c-B (FLE_BASALT_MTP_KETTE=1): the greedy draft chain on the device (llama_fle_mtp_chain_request / _get in llama.h)
void    fle_basalt_mtp_chain_request(const llama_context * ctx_dft, int32_t n);
void    fle_basalt_mtp_chain_wurf(float inv_td, uint64_t seed, uint64_t n);   // FLE_WURF
void    fle_basalt_mtp_chain_stopp(int32_t (*weiter)(const float * feat, int32_t k));   // after chain_wurf: ends the chain early
void    fle_basalt_mtp_vocab_kontext(const int32_t * ids, int32_t n);   // FLE_MTP_VOCAB_KONTEXT: joins the shortlist at the next draft step
const float * fle_basalt_mtp_chain_feat();
bool    fle_basalt_owns();
int32_t fle_basalt_mtp_chain_get(const llama_context * ctx_dft, int32_t * tokens, int32_t n_max);
// FLE 2.1 D1-S1 (FLE_BASALT_KETTE_TOK0): the last draft step of ctx_dft computed the whole chain (decode then leaves the logits row on the device), and
// the last ubatch of ctx_dft was a draft step on Basalt (its graph did not run, so FLE_MTP_ARGMAX_GPU has no node result to read)
bool    fle_basalt_mtp_chain_ready(const llama_context * ctx_dft);
bool    fle_basalt_mtp_stepped(const llama_context * ctx_dft);
// qwen4exp.cpp: FLE's draft shortlist head on the device (fle_mtp_vocab_w, fle_mtp_vocab_ids); false without a shortlist
bool fle_mtp_vocab_device(const void ** w, const int32_t ** ids, int64_t * n, int * type);
// V2f (Marble, FLE_BASALT_KAND=1): the window builds the top-n candidates of every output row on the device; decode leaves the logits rows on the device (read on demand)
// and the sampler (FLE_SAMPLE_TOPK path) takes the list.  fle_basalt_kand_get: lists of the ubatch that just ran on lctx with n_rows output rows (0 = none);
// row j at ids + j * n / vals + j * n, bit j of bad = row j unusable.  FLE_BASALT_KAND_PRUEF=1: decode still reads the rows and checks every list (fle_basalt_kand_check).
int32_t fle_basalt_kand_get(const llama_context * lctx, int64_t n_rows, const int32_t ** ids, const float ** vals, uint32_t * bad);
bool    fle_basalt_kand_pruef();
void    fle_basalt_kand_note_flush();
void    fle_basalt_kand_check(const float * logits, int64_t n_rows, int32_t n_vocab, int32_t n, const int32_t * ids, const float * vals, uint32_t bad);

#endif // FLE_BASALT_DECODE
