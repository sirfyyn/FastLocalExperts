// Adapted from Basalt src/prefill/mmq/instances/mmq_mxfp4.cu @ cad2bacd (v0.10.0) (MIT, Copyright (c) 2026 Jesús Gulfo; this part derives from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors)
// SPDX-License-Identifier: MIT
// Explicit instantiation of the MMQ kernel for MXFP4 (Basalt, the IQ4_NL instantiation adapted: same traits, the
// E8M0 scale).  Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
#include "../mmq.cuh"

DECL_MMQ_CASE(GGML_TYPE_MXFP4);
