// FLE (stage 1a): minimal stand-in for Basalt's include/basalt/core/gpu_mem_info.hpp @ cad2bacd (v0.10.0) (MIT, Copyright (c)
// 2026 Jesús Gulfo).  Basalt's header also asks NVML (through platform/dynlib.hpp) and the host's free RAM for integrated
// GPUs; FLE runs on discrete cards only, and the prompt GEMMs (prefill/gemm.cu) need just the free / total bytes of the
// current device, so this is cudaMemGetInfo.
#pragma once

#include <cstddef>

#include <cuda_runtime.h>

namespace basalt::core {

/// Free and total bytes of the current device (cudaMemGetInfo).
inline cudaError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) { return cudaMemGetInfo(free_bytes, total_bytes); }

}  // namespace basalt::core
