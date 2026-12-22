// Adapted from Basalt src/prefill/mmq/instances/mmq_nvfp4.cu @ cad2bacd (v0.10.0) (MIT, Copyright (c) 2026 Jesús Gulfo; this part derives from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors)
// SPDX-License-Identifier: MIT
// Explicit instantiation of the MMQ kernel for NVFP4 (Basalt's tile loader, llama.cpp's per-16-scale dot); the
// pattern of llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/template-instances.
// Copyright (c) 2023-2026 The ggml authors.  MIT licence: see THIRD_PARTY_LICENSES.
#include "../mmq.cuh"

DECL_MMQ_CASE(GGML_TYPE_NVFP4);
