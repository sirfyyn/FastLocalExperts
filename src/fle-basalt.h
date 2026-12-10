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
    bool                      selftest_ok = false;
};

// Loads once (thread-safe) when FLE_BASALT=1; returns nullptr when the switch is off, the library is missing or the
// self-test failed.  FLE_BASALT_LIB names the library file, FLE_BASALT_GPU the device of the self-test (default 0).
const fle_basalt_api * fle_basalt_get();

#endif // FLE_BASALT_DECODE
