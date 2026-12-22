// fle_prompt.h - FLE code (MIT like the rest of FLE): prefill in FLE, stage 1b - the layer chain of a prompt ubatch (fle_prompt.cu) on the arena of
// fle_shadow.cu.  The arena (GDN state, conv and PLE history, indexer state) and FLE's cells come in as pointers; the chain writes them in place.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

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
};

struct PromptOut {
    float* h_dev[2] = {};                 ///< device destinations of the h rows (F32 [8192] a row), nullptr: none
    int64_t h_ld[2] = {};                 ///< bytes from one destination row to the next
    const int32_t* h_idx[2] = {};         ///< host: destination row of output row j (nullptr: j)
    float* logits_all = nullptr;          ///< device [n_out][248320]: the logits of every output row (the prompt head of fle_prompt.cu); nullptr: none
    int (*ple_ready)(void*) = nullptr;    ///< called once before the PLE rows are first read (0 = ready); nullptr: they are ready at the call
    void* ple_user = nullptr;
};

struct Prompt;
/// The chain's buffers for chunks of up to Tmax rows, on `cs`.  nullptr and `why` set when the model is not one this path takes (FLE goes on with
/// its own prompt path).  Throws on CUDA errors.
bool prompt_takes(const Weights& W, std::string& why, bool& native);
Prompt* prompt_make(const Weights& W, int gpu, cudaStream_t cs, const PromptIo& io, int Tmax, std::string& why);
void prompt_free(Prompt* p);
/// T rows from position pos (the arena's valid position); rows t < n_skip were computed by FLE (their cells stay).  The arena advances by T rows.
/// The h rows of the rows t >= n_skip go to `out`.  Returns the device FP32 row of the LAST row (valid until the next call) for the head.
const float* prompt_run(Prompt& P, const PromptIo& io, int64_t pos, int64_t T, int n_skip, const float* emb_host, const float* ple_host, const PromptOut& out);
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
/// target's h rows (FP32 [8192] each).  Uses the chain's buffers (the main prompt chain must exist).
void prompt_mtp_rows(Prompt& P, const MtpPromptIo& io, int64_t pos0, int64_t T, const float* emb_host, const float* const* h_rows);
/// The FP32 rows of the last chunk (row 0 of it first) and the chunk size: the check mode compares them.
const float* prompt_rows(const Prompt& P);
int prompt_tmax(const Prompt& P);
/// One line of counters (runs, rows, host time of the expert grouping).
std::string prompt_stats(const Prompt& P);

}  // namespace fle_basalt
