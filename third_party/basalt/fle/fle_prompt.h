// fle_prompt.h - FLE code (MIT like the rest of FLE): prefill in FLE, stage 1b - the layer chain of a prompt ubatch (fle_prompt.cu) on the arena of
// fle_shadow.cu.  The arena (GDN state, conv and PLE history, indexer state) and FLE's cells come in as pointers; the chain writes them in place.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

struct fle_basalt_cells;   // fle_basalt.h

namespace fle_basalt {

class Weights;

struct PromptIo {
    float* gdn = nullptr;                 ///< the arena's GDN rows ([r][h][c] state, then the conv history [C][3]), gdn_floats apart
    size_t gdn_floats = 0, gdn_s_floats = 0;
    int gi[40] = {};                      ///< GDN ordinal of layer il (-1 for QSA layers)
    float* idx_tail[40] = {};             ///< QSA layers: the indexer state
    float* idx_dead[40] = {};
    float* idx_pooled[40] = {};
    int32_t* idx_block_pos[40] = {};
    const void* k[40] = {};               ///< QSA layers: FLE's q8_0 cells (cell = position)
    const void* v[40] = {};
    const void* idx[40] = {};
    int64_t kv_row_bytes = 0, idx_row_bytes = 0;
    int rot = 0;                          ///< FLE's rotation of the q8_0 cells (bit 0 K, bit 1 V)
    float* ple_hist = nullptr;            ///< the arena's PLE history of layer 1
    int64_t max_cells = 0, cap = 0;
    basalt::kernels::QsaShapes S;
    bool rows_bf16 = false;               ///< the calls bring BF16 rows: buffers of half the size
};

struct PromptOut {
    float* h_dev[2] = {};                 ///< device destinations of the h rows (F32 [8192] a row), nullptr: none
    int64_t h_ld[2] = {};                 ///< bytes from one destination row to the next
    const int32_t* h_idx[2] = {};         ///< host: destination row of output row j (nullptr: j)
    float* logits_all = nullptr;          ///< device [n_out][248320]: the logits of every output row (the prompt head of fle_prompt.cu); nullptr: none
    int (*ple_ready)(void*) = nullptr;    ///< called once before the PLE rows are first read (0 = ready); nullptr: they are ready at the call
    void* ple_user = nullptr;
    bool rows_pinned = false;             ///< emb_host and ple_host are page-locked and stay valid until the caller has synchronized the chain's stream
    bool rows_bf16 = false;               ///< emb_host and ple_host are BF16 rows (else FP32)
    uint64_t emb_id = 0;                  ///< names the embedding rows (fle_basalt_prompt_args::embd_id)
    const void* (*next_embd)(void*, int32_t*, uint64_t*) = nullptr;   ///< the next call's rows, asked after the last launch
    void* next_user = nullptr;
    // the state after rows [0, save_rows[k]) of the call, into page-locked host rows (fle_basalt_prompt_args::n_save); done after prompt_side_wait
    int n_save = 0;
    const int32_t* save_rows = nullptr;
    const fle_basalt_cells* save_cells = nullptr;
    void (*save_ready)(void*, int32_t) = nullptr;
    void* save_user = nullptr;
};

/// The arena's rows of one GDN layer (state, then the conv history) / of the PLE history in the layout of FLE's recurrent row, device to device (fle_shadow.cu).  r: the first 3
/// columns [column][8192] with replay, else [8192][3]; the PLE row the same with 9 columns.
constexpr size_t kRowS = (size_t) 32 * 128 * 128, kRowR = (size_t) 8192 * 3, kRowPle = (size_t) 8192 * 9;   ///< floats
void state_row_gdn(const float* arena, float* s, float* r, bool replay, cudaStream_t cs);
void state_row_ple(const float* arena, float* p, bool replay, cudaStream_t cs);

struct Prompt;
/// The chain's buffers for chunks of up to Tmax rows, on `cs`.  nullptr and `why` set when the model is not one this path takes (FLE goes on with
/// its own prompt path).  Throws on CUDA errors.
bool prompt_takes(const Weights& W, std::string& why, bool& native);
/// FLE_BASALT_PROMPT_LEAN (default 1): the buffers sized for the paths that run, and the wider chunk ladder of fle_basalt_prompt_run; 0: the sizes and the ladder before it.
bool prompt_lean();
Prompt* prompt_make(const Weights& W, int gpu, cudaStream_t cs, const PromptIo& io, int Tmax, std::string& why);
void prompt_free(Prompt* p);
/// T rows from position pos (the arena's valid position); rows t < n_skip were computed by FLE (their cells stay).  The arena advances by T rows.
/// The h rows of the rows t >= n_skip go to `out`.  Returns the device FP32 row of the LAST row (valid until the next call) for the head.
/// emb_host, ple_host: [T][2048] FP32 or BF16 (out.rows_bf16).
const float* prompt_run(Prompt& P, const PromptIo& io, int64_t pos, int64_t T, int n_skip, const void* emb_host, const void* ple_host, const PromptOut& out);
/// Waits for the side streams: the states of PromptOut::n_save are in the caller's memory, the rows of next_embd are read (after prompt_run, before the caller goes on).
void prompt_side_wait(Prompt& P);
/// FLE_BASALT_PROMPT_LEIHE (bits, default 0; only with experts in host memory): 1: the ring that streams the experts lies in slots of FLE's MoE cache while a prompt is read
/// (660 to 810 MiB on 16 GB cards); this call brings the slots' experts back from host memory (nothing to do when none are lent).  Every reader of the banks calls it first: the
/// windows and the single step, and FLE before its own graph (fle_basalt_banks_return).  2: layers on the MMQ kernels read the experts the cache holds in place.  4: check after
/// every return.  Lossless: only where an expert is read from changes.
void prompt_banks_return(Prompt& P);
int prompt_caps();   ///< FLE_BASALT_CAPS_*
/// For the self-test (fle_prompt_save_selftest.cu): BF16 rows [T][2048] into the four residual streams [T][4][2048], and to FP32 rows.
void prompt_rows16_broadcast(const uint16_t* e, uint16_t* R, int64_t T, cudaStream_t cs);
void prompt_rows16_widen(const uint16_t* e, float* y, int64_t T, cudaStream_t cs);
/// The MTP draft layer's state and cells for its prompt rows (draft context catch-up of a prompt ubatch).
struct Layer;
struct MtpNextn;
struct MtpPromptIo {
    const Layer* L = nullptr;
    const MtpNextn* nx = nullptr;
    float *idx_tail = nullptr, *idx_dead = nullptr, *idx_pooled = nullptr;
    int32_t* idx_block_pos = nullptr;
    const void *k = nullptr, *v = nullptr, *idx = nullptr;   ///< the draft context's q8_0 cells of the layer
    int64_t kv_row_bytes = 0, idx_row_bytes = 0;
    int rot = 0;
    int64_t max_cells = 0;
    basalt::kernels::QsaShapes S;
};
/// T rows from pos0: K / V and the indexer of the draft layer (no outputs).  emb_host: the rows' draft token embeddings [T][2048]; h_rows: device pointers to the
/// target's h rows (FP32 [8192] each).  Uses the chain's buffers (the main prompt chain must exist).  bf16: emb_host is BF16; emb_id: see fle_basalt_mtp_rows_args.
void prompt_mtp_rows(Prompt& P, const MtpPromptIo& io, int64_t pos0, int64_t T, const void* emb_host, const float* const* h_rows, bool bf16 = false, uint64_t emb_id = 0);
/// The FP32 rows of the last chunk (row 0 of it first) and the chunk size: the check mode compares them.
const float* prompt_rows(const Prompt& P);
int prompt_tmax(const Prompt& P);
/// One line of counters (runs, rows, host time of the expert grouping).
std::string prompt_stats(const Prompt& P);

}  // namespace fle_basalt
