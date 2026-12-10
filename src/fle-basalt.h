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
    int                       (*mem_info)(int, uint64_t *, uint64_t *) = nullptr;
    fle_basalt_last_error_t      last_error      = nullptr;
    bool                      selftest_ok = false;
};

// Loads once (thread-safe) when FLE_BASALT=1; returns nullptr when the switch is off, the library is missing or the
// self-test failed.  FLE_BASALT_LIB names the library file, FLE_BASALT_GPU the device of the self-test (default 0).
const fle_basalt_api * fle_basalt_get();

// S2a shadow mode (FLE_BASALT=schatten), src/fle-basalt-shadow.cpp.  The hooks in llama_context::process_ubatch and in the PLE input are
// `if (fle_basalt_shadow_on())`: one static bool test when the shadow is off.
struct llama_context;
struct llama_ubatch;
class  llm_graph_result;

bool fle_basalt_shadow_requested();   // FLE_BASALT=schatten
inline bool fle_basalt_shadow_on() {
    static const bool on = fle_basalt_shadow_requested();
    return on;
}
void fle_basalt_shadow_pre (llama_context & lctx, const llama_ubatch & ubatch);                         // before the memory is applied: hand-over
void fle_basalt_shadow_post(llama_context & lctx, const llama_ubatch & ubatch, llm_graph_result * res);  // after FLE's graph: Basalt's step and the comparison
void fle_basalt_note_ple_rows(const int32_t * idx, size_t n);                                           // the PLE rows set_input gathered for this ubatch

#endif // FLE_BASALT_DECODE
