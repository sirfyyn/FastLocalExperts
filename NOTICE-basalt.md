# Adoptions from Basalt

FLE's optional decode path for Qwen4-35B-A3B (`FLE_BASALT_DECODE=ON`, runtime switch `FLE_BASALT=1`) builds Basalt's
decode kernels as a separate shared library `libfle-basalt.so` (`third_party/basalt/`). The library is loaded with
`dlopen()`; nothing is linked into `libggml-cuda` or `libllama`. The option is off by default.

Source: **Basalt** (https://github.com/jesdga95/basalt), commit `07bf510c73d7ef753e47f8aaefcf5cccb471b27f`
(2026-12-07), Copyright (c) 2026 Jesús Gulfo, **MIT License** (full text: [licenses/LICENSE-MIT-Basalt](licenses/LICENSE-MIT-Basalt)).
Basalt is itself a fork of **Strata** (https://github.com/Niko1221/Strata, Copyright (c) 2026 Niko1221 and the Strata
contributors, MIT); every file carries the header

    Adapted from Basalt <path> @ 07bf510c (MIT, Copyright (c) 2026 Jesús Gulfo; originated in Strata, MIT)

and, where FLE changed it, a line `FLE changes: ...`. Basalt's own list of third-party material (`THIRD_PARTY_LICENSES`) was
checked against the files taken over; what applies to them is below.

## What is taken over

119 files adapted from Basalt, 34560 lines (counted with the added headers): kernels for the hyper-connection read, the GDN mid chain,
Q8_0 / K-quant matrix-vector products, the router, grouped experts, the shared expert, sparse attention (QSA), the per-layer embedding (PLE) block of layer 1 and the window
helper kernels, plus the headers they include. FLE's own files in the same tree are listed after them.

| File (below `third_party/basalt/`) | Lines | FLE changes |
|---|---:|---|
| `include/basalt/artifact/gguf_reader.hpp` | 710 | none (header added) |
| `include/basalt/artifact/gguf_split.hpp` | 51 | none (header added) |
| `include/basalt/core/device.hpp` | 118 | none (header added) |
| `include/basalt/core/device_copy.hpp` | 69 | none (header added) |
| `include/basalt/core/diag.hpp` | 38 | none (header added) |
| `include/basalt/ggml/ggml_common.h` | 1835 | none (header added) |
| `include/basalt/kernels/bf16_bits.hpp` | 53 | none (header added) |
| `include/basalt/kernels/bf16_gemv.hpp` | 77 | none (header added) |
| `include/basalt/kernels/cpu/exl3_cpu.hpp` | 110 | none (header added) |
| `include/basalt/kernels/cpu/native_expert.hpp` | 77 | none (header added) |
| `include/basalt/kernels/doorbell.cuh` | 44 | none (header added) |
| `include/basalt/kernels/dp4a.hpp` | 13 | none (header added) |
| `include/basalt/kernels/elementwise.hpp` | 143 | none (header added) |
| `include/basalt/kernels/exl3_kernels.hpp` | 50 | none (header added) |
| `include/basalt/kernels/f16_bits.hpp` | 93 | none (header added) |
| `include/basalt/kernels/gdn_commit.cuh` | 134 | none (header added) |
| `include/basalt/kernels/gdn_window.hpp` | 137 | none (header added) |
| `include/basalt/kernels/iq_kernels.hpp` | 152 | none (header added) |
| `include/basalt/kernels/kv_fp4.cuh` | 89 | none (header added) |
| `include/basalt/kernels/kv_k8v5.cuh` | 121 | none (header added) |
| `include/basalt/kernels/mxfp4_scale.hpp` | 14 | none (header added) |
| `include/basalt/kernels/native_mmvq.hpp` | 169 | none (header added) |
| `include/basalt/kernels/packed_byte.hpp` | 18 | none (header added) |
| `include/basalt/kernels/pdl.hpp` | 158 | none (header added) |
| `include/basalt/kernels/q8_1_finite.hpp` | 33 | none (header added) |
| `include/basalt/kernels/q8_1_fm.cuh` | 45 | none (header added) |
| `include/basalt/kernels/quantize_act.hpp` | 59 | none (header added) |
| `include/basalt/kernels/rope_scaling.hpp` | 190 | none (header added) |
| `include/basalt/kernels/route_lossy.hpp` | 63 | none (header added) |
| `include/basalt/kernels/wait_abort.hpp` | 58 | none (header added) |
| `include/basalt/kernels/window_segs.hpp` | 49 | none (header added) |
| `include/basalt/log.hpp` | 158 | none (header added) |
| `include/basalt/model/batch_rows.hpp` | 15 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/dec_moe.hpp` | 273 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/dense_tc.hpp` | 82 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp` | 25 | comment reworded; the functions are stubs in FLE (hc_fp8_mix_stub.cu). |
| `include/basalt/models/qwen4exp/kernels/hc_fused.hpp` | 146 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/kv_k8v5.hpp` | 52 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/kv_q4.hpp` | 61 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/kv_q8.hpp` | 41 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/kv_stream.hpp` | 108 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/mid_chain.hpp` | 56 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/mrope.hpp` | 66 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/native_gr_norm.hpp` | 19 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/native_moe.hpp` | 17 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/native_ple_postops.hpp` | 59 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/native_qsa.hpp` | 26 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp` | 74 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/native_rope.hpp` | 19 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/native_router.hpp` | 46 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/ngram.hpp` | 252 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/ple.hpp` | 113 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/qsa.hpp` | 355 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp` | 38 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp` | 68 | S5: `QsaDecKvPost::k_fq8`, `v_fq8`, `fq8_row_bytes`, `fq8_skip`, `fq8_rot`. |
| `include/basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp` | 50 | S5: `QsaAttnPools::k_fq8`, `v_fq8`, `fq8_row_bytes`, `fq8_vrot`. |
| `include/basalt/models/qwen4exp/kernels/qsa_seg.hpp` | 130 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/qsa_select.hpp` | 91 | removed the declarations of qsa_block_scores_bf16* and qsa_block_topk_part* (NInfer-derived, not built). |
| `include/basalt/models/qwen4exp/kernels/qsa_two_pass.hpp` | 142 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/rope.hpp` | 65 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/rope_scaling.hpp` | 31 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/s2_gemv_q8.hpp` | 23 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/s_gemv.hpp` | 105 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/shared_expert.hpp` | 101 | none (header added) |
| `include/basalt/models/qwen4exp/kernels/verify_kernels.hpp` | 219 | the definitions of the mtp_* draft-chain functions declared here are not built. |
| `include/basalt/models/qwen4exp/shape.hpp` | 49 | none (header added) |
| `include/basalt/platform/file.hpp` | 166 | none (header added) |
| `include/basalt/platform/format_check.hpp` | 10 | none (header added) |
| `include/basalt/platform/mapped_file.hpp` | 75 | none (header added) |
| `include/basalt/platform/memory.hpp` | 388 | none (header added) |
| `src/core/device_plan.cu` | 37 | only plan_sms_device() and plan_sms() (Basalt lines 37-62); the rest of device.cu (NVML, memory, poison kernels) is not part of this build. |
| `src/kernels/cuda/elementwise.cu` | 438 | none (header added) |
| `src/kernels/cuda/gdn_commit.cu` | 49 | none (header added) |
| `src/kernels/cuda/gdn_window.cu` | 951 | none (header added) |
| `src/kernels/cuda/gu2.cuh` | 511 | none (header added) |
| `src/kernels/cuda/iq_kernels.cu` | 3841 | removed the include of nvfp4_grouped_mma.cuh (Apache-2.0) and the NVFP4/MXFP8 persistent-grid expert kernels and their dispatch branches. |
| `src/kernels/cuda/native_bf16.cu` | 476 | none (header added) |
| `src/kernels/cuda/native_mmvq.cu` | 3122 | none (header added) |
| `src/kernels/cuda/quantize_act.cu` | 288 | none (header added) |
| `src/kernels/cuda/wait_abort.cu` | 146 | none (header added) |
| `src/models/qwen4exp/kernels/attn_chain_bound.cuh` | 27 | none (header added) |
| `src/models/qwen4exp/kernels/attn_chain_kernel.cuh` | 240 | none (header added) |
| `src/models/qwen4exp/kernels/dense_tc.cu` | 1681 | none (header added) |
| `src/models/qwen4exp/kernels/hc_fused.cu` | 2216 | taken from Basalt-port M2b (up matrices scaled per 16 values, GU = 16; KLD limit, lab book L-097); comment on the FP8 mix chain reworded. |
| `src/models/qwen4exp/kernels/hc_fused_a3b.cu` | 8 | none (header added) |
| `src/models/qwen4exp/kernels/kv_q8.cu` | 135 | none (header added) |
| `src/models/qwen4exp/kernels/kv_stream.cu` | 354 | none (header added) |
| `src/models/qwen4exp/kernels/mid_chain.cu` | 755 | none (header added) |
| `src/models/qwen4exp/kernels/mid_chain_a3b.cu` | 10 | none (header added) |
| `src/models/qwen4exp/kernels/native_gr_norm.cu` | 103 | none (header added) |
| `src/models/qwen4exp/kernels/native_moe.cu` | 306 | none (header added) |
| `src/models/qwen4exp/kernels/native_ple_postops.cu` | 72 | none (header added) |
| `src/models/qwen4exp/kernels/native_ple_postops_body.inc` | 411 | none (header added) |
| `src/models/qwen4exp/kernels/native_qsa.cu` | 124 | none (header added) |
| `src/models/qwen4exp/kernels/native_qsa_indexer.cu` | 91 | none (header added) |
| `src/models/qwen4exp/kernels/native_qsa_indexer_body.inc` | 381 | none (header added) |
| `src/models/qwen4exp/kernels/native_rope.cu` | 129 | none (header added) |
| `src/models/qwen4exp/kernels/native_router.cu` | 420 | none (header added) |
| `src/models/qwen4exp/kernels/ple.cu` | 224 | none (header added) |
| `src/models/qwen4exp/kernels/qsa.cu` | 802 | none (header added) |
| `src/models/qwen4exp/kernels/qsa_dec_attn.cu` | 74 | none (header added) |
| `src/models/qwen4exp/kernels/qsa_dec_attn_body.inc` | 1312 | Apache-2.0 section marked (NInfer); S5: KV mode 7 (FLE's q8_0 rows) in `verify_attn`, output rotation in `verify_attn_merge`, dispatch (marked `FLE change (S5)`). |
| `src/models/qwen4exp/kernels/qsa_dec_fused.cu` | 80 | none (header added) |
| `src/models/qwen4exp/kernels/qsa_dec_fused_body.inc` | 472 | S5: `fle_fwht64`, `fle_q8_0_store`, K/V into FLE's q8_0 rows in `kv_post_dev` (marked `FLE change (S5)`). |
| `src/models/qwen4exp/kernels/qsa_decode_attn.cu` | 75 | none (header added) |
| `src/models/qwen4exp/kernels/qsa_decode_attn_body.inc` | 402 | none (header added) |
| `src/models/qwen4exp/kernels/qsa_select.cu` | 2012 | removed the BF16-MMA block scorer (adapted from NInfer, Apache-2.0) and its host functions. |
| `src/models/qwen4exp/kernels/qsa_select_wide.cu` | 108 | none (header added) |
| `src/models/qwen4exp/kernels/resident_plan.cuh` | 159 | none (header added) |
| `src/models/qwen4exp/kernels/rope.cu` | 137 | none (header added) |
| `src/models/qwen4exp/kernels/s2_gemv_q8.cu` | 96 | none (header added) |
| `src/models/qwen4exp/kernels/s_gemv.cu` | 680 | none (header added) |
| `src/models/qwen4exp/kernels/shared_expert.cu` | 336 | none (header added) |
| `src/models/qwen4exp/kernels/smem_opt_in.cuh` | 37 | none (header added) |
| `src/models/qwen4exp/kernels/verify_kernels.cu` | 1072 | removed the MTP draft-chain kernels and the include of core/draft_cum.hpp (NInfer-derived, Apache-2.0). |
| `tools/check_cu_includes.sh` | 39 | runs in third_party/basalt (grep instead of git grep; src and include only); allow list cut down to the includes of this tree. |
| `tools/check_pdl_order.py` | 269 | none (the allow list pdl_order.allow is Basalt's, kernels of other files are not built here). |
| `tools/cu_includes.allow` | 9 | the lines of files that are not part of this tree (dec_moe_prelude.cuh, qsa_mid.cu) removed. |
| `tools/pdl_order.allow` | 59 | none (header added) |

### FLE's own files in `third_party/basalt/` (MIT, like the rest of FLE)

- `fle/fle_basalt.cu` (179 lines)
- `fle/fle_stubs.cu` (40 lines)
- `src/models/qwen4exp/kernels/hc_fp8_mix_stub.cu` (12 lines)

`src/core/device_plan.cu` is the part of Basalt's `src/core/device.cu` (`plan_sms`, `plan_sms_device`) the kernels call; the rest of
that file is not taken over. `hc_fused.cu` is Basalt's file with FLE's own change from the Basalt port step M2b (up matrices
scaled per 16 values instead of 32, lab book L-097).

## Parts that are not Basalt-original

### ggml / llama.cpp (MIT)

`include/basalt/ggml/ggml_common.h` and the dequantization and dot-product code in `native_mmvq.cu`, `iq_kernels.cu` and `gu2.cuh`
come from llama.cpp (https://github.com/ggml-org/llama.cpp, commit 3cf03257f219afbe7334045ff7c6a06ac68c627d, Copyright (c)
2023-2026 The ggml authors, MIT) through Basalt. FLE is a fork of llama.cpp and carries the same licence text in `LICENSE`.

### ExLlamaV3 (MIT)

`include/basalt/kernels/exl3_kernels.hpp` and `include/basalt/kernels/cpu/exl3_cpu.hpp` are declarations for the EXL3 weight format
(https://github.com/turboderp-org/exllamav3, MIT). They are included by `iq_kernels.cu`; the kernels behind them are not built
(`fle/fle_stubs.cu` stops the process if an EXL3 expert were ever selected, which a GGUF model never does).

### NInfer (Apache License 2.0), kept

`src/models/qwen4exp/kernels/qsa_dec_attn_body.inc`, the section marked `BEGIN Apache-2.0 section` ... `END Apache-2.0 section`
(Basalt lines 737-1171: `verify_attn`, the INT8 tensor-core attention for 8 query heads per KV head and its helpers) is adapted
from **NInfer** (https://github.com/Neroued/ninfer, by Neroued and the ninfer contributors), `sparse_gqa` compact and cache kernels
(`src/ops/softmax_attention/qsa/sparse_gqa/compact.cuh`, `cache.cuh`, `kernel.cuh`). It is licensed under the Apache License, Version 2.0
(full text: [licenses/LICENSE-Apache-2.0](licenses/LICENSE-Apache-2.0)). FLE changed the section only by the markers and, in step S5
(2026-12-11), by code marked `FLE change (S5)`: `VSmem` and `verify_attn` take a template flag `FQ8` that stages FLE's own q8_0 cache rows
(ggml `block_q8_0`, 34 bytes) and expands them with the same `v_expand8`, `verify_attn_launch` instantiates it, and `verify_attn_merge`
can rotate a head's output back with a 64-point Walsh-Hadamard transform (`AttnArgs::vrot`).
Basalt's own wording (`THIRD_PARTY_LICENSES`): the query heads as the MMA's columns, K . Q^T and V^T . P in fp16, the probabilities'
fragment exchange, the INT8-to-fp16 expansion, and a whole-prefix packet of one sequence's queries sharing the staged tile.
The rest of the file and of Basalt is not from NInfer. NInfer itself is the base of Infernix (see `NOTICE-infernix.md`).

### Apache-licensed Basalt parts that were left out

| Basalt part | Origin | What FLE did |
|---|---|---|
| `src/models/qwen4exp/kernels/hc_fp8_mix.cu` | NInfer (FP8 gated-residual mix), Apache-2.0 | not taken; `hc_fp8_mix_stub.cu` answers `hc_fp8_mix_has() == false`, so the 2048-wide read uses Basalt's own 8-bit-copy kernel |
| `src/kernels/cuda/nvfp4_grouped_mma.cuh` | ingine-batch (https://github.com/satellitedown/ingine-batch), Apache-2.0 | not taken; the include and the NVFP4 / MXFP8 persistent-grid expert kernels and their dispatch branches were removed from `iq_kernels.cu` |
| `src/models/qwen4exp/kernels/qsa_select.cu` lines 300-417 (`block_scores_bf16_kernel`) and its host functions | NInfer indexer scorer (`indexer/score.cuh`), Apache-2.0 | removed, with the declarations in `qsa_select.hpp` |
| `include/basalt/core/draft_cum.hpp` | NInfer speculative controller, Apache-2.0 | not taken; the MTP draft-chain kernels of `verify_kernels.cu` that used it were removed (FLE drafts in ggml) |
| `dense_sk.cu`, `dense_w8a8.cu`, `qsa_topk_part.cu`, `head_topk.cu`, `q8_mma.cu` | NInfer / Infernix, Apache-2.0 | not taken; `fle/fle_stubs.cu` answers `dense_sk_supported() == false` |

Everything else of Basalt's Apache-licensed material (prefill, FP4 / FP8 GEMMs, the draft models, the dense stack) is not part of FLE.

## Build and checks

- CMake option `FLE_BASALT_DECODE` (default `OFF`): builds `third_party/basalt` as `libfle-basalt.so`, C++20 / CUDA 20, `sm_120`,
  `-DBASALT_CUDA_CC=120`, `--use_fast_math` only on the files Basalt builds with it, `-fvisibility=hidden` and a version script that
  exports only `fle_basalt_*` (`nm -D` is part of the S0 check).
- `third_party/basalt/tools/check_cu_includes.sh` and `check_pdl_order.py` (with their allow lists) are Basalt's checks, adapted as noted in their headers.
