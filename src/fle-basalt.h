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
    fle_basalt_window_rows_t       window_rows       = nullptr;   // FLE_BASALT_VHEAD: whole logits rows of the last window on demand
    fle_basalt_state_digest_t      state_digest      = nullptr;
    fle_basalt_prompt_run_t        prompt_run        = nullptr;   // prefill stage 1b (API 10)
    fle_basalt_mtp_prompt_t        mtp_prompt        = nullptr;   // prefill: draft-context prompt ubatches (API 10)
    fle_basalt_caps_t              caps              = nullptr;   // API 12: FLE_BASALT_CAPS_*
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
struct llama_batch;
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
// FLE_CKPT_ASYNC (default 1): llama_context::state_seq_get_data into page-locked memory on a stream of its own; 0 = not done here.  The bytes are complete after _wait (any thread)
size_t fle_basalt_state_async(llama_context & lctx, uint8_t * dst, size_t size, int32_t seq_id, uint32_t flags);
void   fle_basalt_state_wait();
// FLE_PROMPT_SCHNITTFREI: checkpoints inside a prompt ubatch.  The server names token counts ("Marken") before it decodes, with page-locked memory for each; the prompt chain saves
// the recurrence state after that many tokens there, in the bytes of llama_state_seq_get_data_ext(PARTIAL_ONLY), without a write-back and without a cut.
// _bereit: 1 = the chain will take a prompt batch of this sequence from position n_past on and can save states; bytes = size of one state, zeile = bytes of an h_nextn row
int    fle_basalt_marken_bereit(llama_context & lctx, int32_t seq_id, int64_t n_past, size_t * bytes, size_t * zeile);
// n = 0: forget them.  warten(user, i) returns when nobody reads dst[i] any more (called before the first byte is written)
void   fle_basalt_marken(const llama_context * lctx, int32_t seq_id, int32_t n, const int32_t * n_tokens, uint8_t * const * dst, size_t size, void (*warten)(void *, int32_t), void * user);
size_t fle_basalt_marke(const llama_context * lctx, int32_t i);   // the bytes of state i, 0 = not saved: its rows did not run through the prompt chain
// the same bytes for a context whose recurrent memory has no layers (the MTP draft): sequence seq_id as it was with its first n_tokens tokens.  0 = not such a context
size_t fle_basalt_state_klein(llama_context & lctx, int32_t seq_id, int64_t n_tokens, uint8_t * dst, size_t size);
void fle_basalt_shadow_post(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res);  // after FLE's graph: Basalt's step and the comparison
void fle_basalt_note_ple_rows(const int32_t * idx, size_t n);                                           // the PLE rows set_input gathered for this ubatch
// models/qwen4exp.cpp: the time a decode window spent on its host rows (FLE_PLE_ANSAGE), and the PLE rows of the tokens tok[i0 .. i0 + n) of one text sequence
struct llama_hparams;
void fle_ple_fenster_zeit(double ms, int n_rows);
void fle_ple_rows_of(const llama_hparams & hparams, const int32_t * tok, int64_t i0, int64_t n, int32_t * idx);
// FLE_BASALT_PROMPT_UB=<rows> (default 0 = off): prompt ubatches of up to that many rows for Basalt's prompt chain (FLE_BASALT_PROMPT=2), while FLE's own graph is reserved for
// FLE_BASALT_PROMPT_UB_RESERVE rows (default 1024).  0 when off or when the chain cannot run (no library, other mode).
uint32_t fle_basalt_prompt_ub();
uint32_t fle_basalt_prompt_ub_reserve();
// asked before a batch is split: 1 = the prompt chain takes every ubatch of it, 0 = not this batch, -1 = the chain is off for good
int  fle_basalt_prompt_takes(const llama_context & lctx, const llama_batch & batch);
// the ubatch fle_basalt_shadow_pre just declined is split again: forget it (the record of the ubatch before it stays)
void fle_basalt_prompt_resplit();
// llama_context's destructor: nothing of this context, its memory and its model is touched again; contexts made later in the process run on FLE's own graph
void fle_basalt_context_gone(const llama_context * lctx);
// before the contexts and the model go while the process goes on (the server falls asleep): the library gives its device memory back, the next target context starts it anew
void fle_basalt_ende();
// FLE_BASALT_PROMPT_VORAUS (default 1): the tokens of the whole prompt of sequence 0, so that the host rows of the next ubatch are filled beside the current one
void fle_basalt_prompt_next(const llama_context * lctx, const int32_t * tokens, int32_t n);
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
// FLE_BASALT_VHEAD=1: before decode or a sampler reads the whole rows of lctx's logits tensor that a window with candidate lists left behind: write them (once; else a no-op)
void    fle_basalt_kand_whole_rows(const llama_context * lctx);
void    fle_basalt_kand_check(const float * logits, int64_t n_rows, int32_t n_vocab, int32_t n, const int32_t * ids, const float * vals, uint32_t bad);

#endif // FLE_BASALT_DECODE
