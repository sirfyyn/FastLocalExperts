// fle_basalt.h - C interface of libfle-basalt.so (Basalt's Qwen4 decode kernels, built as an optional shared library).
//
// FLE only: this header and the library are loaded with dlopen() when FLE_BASALT=1 (src/fle-basalt.cpp); nothing in
// libllama / libggml-cuda links against them.  No ggml or llama types cross this interface.
//
// Step S0 (scaffold): version, init (checks the geometry, sets Basalt's active shape to Qwen4-35B-A3B), shutdown,
// invalidate and a real self-test that runs one Basalt kernel (native_quantize_q8_1).  window / commit / handover
// are stubs that return FLE_BASALT_E_NOT_IMPL: they must never be taken for "worked".
//
// Basalt code in the library: MIT, Copyright (c) 2026 Jesus Gulfo (originated in Strata, MIT); one section from NInfer
// (Apache-2.0).  See NOTICE-basalt.md.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLE_BASALT_API_VERSION 1

enum {
    FLE_BASALT_OK          =  0,
    FLE_BASALT_E_ARG       = -1,  // bad argument
    FLE_BASALT_E_SHAPE     = -2,  // geometry is not Qwen4-35B-A3B (Basalt's kA3b shape)
    FLE_BASALT_E_NOT_IMPL  = -3,  // not built yet (stub of step S0)
    FLE_BASALT_E_CUDA      = -4,  // CUDA error
    FLE_BASALT_E_SELFTEST  = -5,  // the self-test found a wrong result
    FLE_BASALT_E_STATE     = -6,  // wrong order of calls
};

typedef struct fle_basalt_ctx fle_basalt_ctx;   // opaque

// Geometry of the model; must equal Basalt's kA3b = {embd 2048, heads 16, gdn_v 32, idx_dim 128, ff 512, lr 256}.
typedef struct fle_basalt_hparams {
    int32_t n_embd;         // 2048
    int32_t n_head;         // 16 attention query heads (head width 256)
    int32_t n_gdn_v_head;   // 32 GDN value heads
    int32_t n_idx_dim;      // 128 indexer head width
    int32_t n_ff_exp;       // 512 routed / shared expert width
    int32_t n_hc_lowrank;   // 256 hyper-connection low rank
    int32_t n_layer;        // 40 (trunk)
    int32_t n_expert;       // 256
    int32_t n_expert_used;  // 8
} fle_basalt_hparams;

// FLE's loaded tensors (step S1): a table of device pointers, Tess names as in the GGUF ("blk.0.attn_qkv_gate.weight", "token_embd.weight", ...).
// `data` = ggml_tensor::data on the GPU the library works on (checked), `type` = ggml_type, `ne` = ggml_tensor::ne, `nbytes` = ggml_nbytes.
// The library copies the table, not the tensors; pointers must stay valid until fle_basalt_shutdown.
typedef struct fle_basalt_tensor {
    const char* name;
    const void* data;
    int32_t     type;
    int32_t     reserved;
    int64_t     ne[4];
    uint64_t    nbytes;
} fle_basalt_tensor;

typedef struct fle_basalt_model_ptrs {
    const fle_basalt_tensor* tensors;
    int64_t                  n_tensors;
} fle_basalt_model_ptrs;

// The window of one decode call (T = 1..8 tokens of one sequence).
typedef struct fle_basalt_window_args {
    int32_t        n_tok;       // T, 1..8
    const int32_t* tok;         // device [T]
    const int32_t* pos;         // device [T]
    const float*   ple_embd;    // device, PLE rows (FLE's own PLE input)
    const int32_t* out_ids;     // device [n_out] rows whose logits are wanted
    int32_t        n_out;
    float*         logits_dst;  // device [n_out][n_vocab]
    float*         h_dst;       // device [rows][n_embd * 4] (h_nextn rows), may be NULL
    void*          stream;      // cudaStream_t FLE computes on
} fle_basalt_window_args;

int         fle_basalt_api_version(void);                       // FLE_BASALT_API_VERSION of the library
const char* fle_basalt_version(void);                           // text, e.g. "fle-basalt 0.1.0-s0 (Basalt 07bf510c)"

// Real self-test on device `gpu`: starts Basalt's native_quantize_q8_1 on a test vector and checks the blocks.
// msg (may be NULL) receives a one-line result.  Returns FLE_BASALT_OK or an error code.
int         fle_basalt_selftest(int gpu, char* msg, size_t msg_len);

// init sets Basalt's active shape to kA3bShape (active_shape_index_ref() = kA3bShape; otherwise Basalt's dispatch
// kernels silently compute with Flash-Next widths) and verifies it.
int         fle_basalt_init(const fle_basalt_hparams* hp, const fle_basalt_model_ptrs* mp, int64_t n_cells, int gpu,
                            fle_basalt_ctx** out);
void        fle_basalt_shutdown(fle_basalt_ctx* ctx);

// Step S1: with a tensor table, fle_basalt_init builds Basalt's weights from FLE's tensors (dense Q8_0/F32/BF16 and the stacked experts in place;
// hc8, router, shexp gate, beta/alpha, PLE converted into new device memory).  On failure it returns an error and fle_basalt_last_error() says why.
const char* fle_basalt_last_error(void);
int         fle_basalt_weights_report(fle_basalt_ctx* ctx, char* buf, size_t n);              // device memory by item, text
int         fle_basalt_mem_info(int gpu, uint64_t* free_bytes, uint64_t* total_bytes);        // cudaMemGetInfo
// Checks (tests/test-fle-basalt-weights.cpp): layer 0 once (T = 1, position 0, state zero) with dumps in the M1 reference format;
// native_expert_grouped parity of the blob layout against FLE's stacked tensors for layer `il`.
int         fle_basalt_check_layer0(fle_basalt_ctx* ctx, int32_t token, const char* out_dir, char* msg, size_t msg_len);
int         fle_basalt_check_expert_parity(fle_basalt_ctx* ctx, int il, char* msg, size_t msg_len);

// Stubs of S0 (FLE_BASALT_E_NOT_IMPL):
int         fle_basalt_window(fle_basalt_ctx* ctx, const fle_basalt_window_args* args);
int         fle_basalt_commit(fle_basalt_ctx* ctx, int32_t n_keep);
int         fle_basalt_handover_in(fle_basalt_ctx* ctx, int32_t seq, int32_t pos);
int         fle_basalt_handover_out(fle_basalt_ctx* ctx, int32_t seq, int32_t pos);
int         fle_basalt_invalidate(fle_basalt_ctx* ctx, int32_t from_pos);   // OK in S0 (nothing to invalidate)

// Function pointer types for the loader.
typedef int         (*fle_basalt_api_version_t)(void);
typedef const char* (*fle_basalt_version_t)(void);
typedef int         (*fle_basalt_selftest_t)(int, char*, size_t);
typedef int         (*fle_basalt_init_t)(const fle_basalt_hparams*, const fle_basalt_model_ptrs*, int64_t, int, fle_basalt_ctx**);
typedef void        (*fle_basalt_shutdown_t)(fle_basalt_ctx*);
typedef int         (*fle_basalt_window_t)(fle_basalt_ctx*, const fle_basalt_window_args*);
typedef int         (*fle_basalt_commit_t)(fle_basalt_ctx*, int32_t);
typedef int         (*fle_basalt_handover_t)(fle_basalt_ctx*, int32_t, int32_t);
typedef int         (*fle_basalt_invalidate_t)(fle_basalt_ctx*, int32_t);

#ifdef __cplusplus
}
#endif
