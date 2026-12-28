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
| `include/basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp` | 35 | comment reworded; `kHcFp8StreamColumns` as upstream main; `hc_fp8_mix_inject` and `hc_fp8_mix_forget` are FLE's. |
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

Stage 1a (prefill in FLE, Basalt v0.10.0 `cad2bacd`, taken under decision Nr. 1977): `src/models/qwen4exp/prefill/kernels_body_hc.inc`,
two sections marked `BEGIN Apache-2.0 section` ... `END Apache-2.0 section`: `gr_up_mix_q_kernel` with its helpers `uq_mma`, `um_col`
(Basalt v0.10.0 lines 213-366) and `hc_read_kernel` (lines 399-570), the prompt path's hyper-connection passes. Basalt's wording
(`THIRD_PARTY_LICENSES` lines 522-526): they follow NInfer's fused prefill mix (`src/ops/gated_residual/mix/fp8/rtx5090/fused_prefill.cuh`,
`shapes/fused_h2048.cu`): the BF16 four-stream residual, one block per token that combines, norms, takes the four injection dots and
encodes the down product's 8-bit rows, and the up product with the stream mix in its epilogue. Licensed under the Apache License,
Version 2.0 ([licenses/LICENSE-Apache-2.0](licenses/LICENSE-Apache-2.0)). FLE 2.2 changed them: `hc_read_kernel` reads the rows that are
needed once as streaming data (Basalt pull request #4022, merged as `e1f31a8a2`); further changes are marked `FLE` in the sections. The
launchers (`hc_read`, `hc_read_f8`, `gr_up_mix_q`, `gr_up_mix_f8` in `kernels_body_entry.inc`) are Basalt's with the arguments for that.

### Apache-licensed Basalt parts that were left out

| Basalt part | Origin | What FLE did |
|---|---|---|
| `src/kernels/cuda/nvfp4_grouped_mma.cuh` | ingine-batch (https://github.com/satellitedown/ingine-batch), Apache-2.0 | not taken; the include and the NVFP4 / MXFP8 persistent-grid expert kernels and their dispatch branches were removed from `iq_kernels.cu` |
| `src/models/qwen4exp/kernels/qsa_select.cu` lines 300-417 (`block_scores_bf16_kernel`) and its host functions | NInfer indexer scorer (`indexer/score.cuh`), Apache-2.0 | removed there; since FLE 2.2 taken as a file of its own, `qsa_select_bf16.cu`, see "Prompt selection and attention" |
| `include/basalt/core/draft_cum.hpp` | NInfer speculative controller, Apache-2.0 | not taken; the MTP draft-chain kernels of `verify_kernels.cu` that used it were removed (FLE drafts in ggml) |
| `dense_w8a8.cu`, `head_topk.cu`, `q8_mma.cu` | NInfer, Apache-2.0 | not taken |

Of Basalt's other Apache-licensed material, the draft models and the dense stack are not part of FLE. The prompt attention, the block top-k, the int8 GEMM and the FP4 and FP8 GEMMs were taken later;
the sections below name them.

## Build and checks

- CMake option `FLE_BASALT_DECODE` (default `OFF`): builds `third_party/basalt` as `libfle-basalt.so`, C++20 / CUDA 20, `sm_120`,
  `-DBASALT_CUDA_CC=120`, `--use_fast_math` only on the files Basalt builds with it, `-fvisibility=hidden` and a version script that
  exports only `fle_basalt_*` (`nm -D` is part of the S0 check).
- `third_party/basalt/tools/check_cu_includes.sh` and `check_pdl_order.py` (with their allow lists) are Basalt's checks, adapted as noted in their headers.

## Stage 1a (prefill in FLE): prompt-path building blocks from Basalt v0.10.0

Source: **Basalt** v0.10.0, commit `cad2bacda0aa37ff0b4276546ebbce1ceda7e03a`, Copyright (c) 2026 Jesús Gulfo, **MIT License**
(the same licence text as above). Built into `libfle-basalt.so` and linked; **not called yet when this section was written (stage 1a), the prompt path has used them since FLE 2.1**: no FLE code path reaches them,
decode behaviour is unchanged. Each file carries the header

    Adapted from Basalt <path> @ cad2bacd (v0.10.0) (MIT, Copyright (c) 2026 Jesús Gulfo; originated in Strata, MIT)

(MMQ, `moe_mmq.cu`, `dequant_bf16.cu` and `ggml.h` instead name llama.cpp as the origin of their code; two kernels of
`kernels_body_hc.inc` are NInfer-derived, Apache-2.0, see "NInfer (Apache License 2.0), kept") and, where FLE changed it,
a line `FLE changes (stage 1a): ...`. Only files that did not exist in this tree were added; where a v0.10.0 file needed a helper
that an existing (07bf510c) header lacks, the helper was added to that header and nothing else in it changed (below).
cuBLAS and cuBLASLt (NVIDIA CUDA Toolkit) are now linked into `libfle-basalt.so` (Basalt loads them with dlopen instead).

57 files, 9780 lines (with the added headers):

| File (below `third_party/basalt/`) | Lines | FLE changes |
|---|---:|---|
| `include/basalt/core/on_device.hpp` | 23 | none (header added) |
| `include/basalt/ggml/ggml.h` | 133 | none (header added); ggml_blck_size / ggml_type_size / ggml_type_name are defined in fle_prefill_stubs.cu. |
| `include/basalt/kernels/dequant_bf16.hpp` | 28 | none (header added) |
| `include/basalt/kernels/gdn_prompt.hpp` | 44 | none (header added); since stage 1b its source gdn_prompt.cu is taken (Apache-2.0, see "Stage 1b"). |
| `include/basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp` | 72 | declarations only; qsa_prompt_union*.cu (Apache-2.0) are not taken, qsa_prompt_union_warm is a no-op in fle_prefill_stubs.cu. |
| `include/basalt/models/qwen4exp/kernels/router_top10.hpp` | 23 | none (header added) |
| `include/basalt/models/qwen4exp/prefill/gemm.hpp` | 161 | none (header added) |
| `include/basalt/models/qwen4exp/prefill/kernels.hpp` | 170 | none (header added) |
| `include/basalt/prefill/i8_gemm.hpp` | 64 | none (header added; as in v0.11.0) |
| `include/basalt/prefill/i8_rows.cuh` | 69 | none (header added) |
| `include/basalt/prefill/moe_fp4.hpp` | 165 | FLE adds `Stacked`, `stacked_fits`, `run_stacked` and `two` for the FP16 token rows; the blob forms (`run`, `run_group`, `run_batch`) are declared only. |
| `include/basalt/prefill/moe_mmq.hpp` | 157 | none (header added) |
| `include/basalt/prefill/moe_mxfp8.hpp` | 83 | declarations only; moe_mxfp8.cu is not taken, its entry points stop with a message (fle_prefill_stubs.cu). |
| `include/basalt/prefill/q8_gemm.hpp` | 71 | none (header added) |
| `src/kernels/cuda/dequant_bf16.cu` | 282 | the include of core/progress.hpp dropped; a failed launch ends with std::exit(1) instead of core::end_engine(1). |
| `src/models/qwen4exp/kernels/router_top10.cu` | 239 | none (header added) |
| `src/models/qwen4exp/prefill/gemm.cu` | 819 | none (header added) |
| `src/models/qwen4exp/prefill/kernels.cu` | 354 | none (header added) |
| `src/models/qwen4exp/prefill/kernels_body.inc` | 69 | none (header added) |
| `src/models/qwen4exp/prefill/kernels_body_entry.inc` | 331 | none (header added) |
| `src/models/qwen4exp/prefill/kernels_body_hc.inc` | 647 | Apache-2.0 sections marked (NInfer): `gr_up_mix_q_kernel`, `hc_read_kernel` (see "NInfer (Apache License 2.0), kept"); code unchanged. |
| `src/models/qwen4exp/prefill/kernels_body_moe.inc` | 159 | none (header added) |
| `src/models/qwen4exp/prefill/kernels_body_qsa.inc` | 162 | none (header added) |
| `src/models/qwen4exp/prefill/ple_warm.hpp` | 102 | none (header added) |
| `src/prefill/moe_mmq.cu` | 478 | none (header added) |
| `src/prefill/q8_gemm.cu` | 728 | none (header added) |
| `src/prefill/mmq/mma.cuh` | 102 | none (header added) |
| `src/prefill/mmq/mmq.cuh` | 1109 | none (header added) |
| `src/prefill/mmq/mmq_common.cuh` | 303 | none (header added) |
| `src/prefill/mmq/mmq_config.cuh` | 352 | none (header added) |
| `src/prefill/mmq/mmq_host.cu` | 104 | none (header added) |
| `src/prefill/mmq/mmq_load_tiles.cuh` | 1110 | none (header added) |
| `src/prefill/mmq/mmq_vec_dot.cuh` | 372 | none (header added) |
| `src/prefill/mmq/quantize.cu` | 280 | none (header added) |
| `src/prefill/mmq/quantize.cuh` | 37 | none (header added) |
| `src/prefill/mmq/quantize_swiglu.cu` | 164 | none (header added) |
| `src/prefill/mmq/vecdotq.cuh` | 75 | none (header added) |
| `src/prefill/mmq/instances/mmq_iq1_m.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_iq1_s.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_iq2_s.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_iq2_xs.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_iq2_xxs.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_iq3_s.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_iq3_xxs.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_iq4_nl.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_iq4_xs.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_mxfp4.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_nvfp4.cu` | 8 | none (header added) |
| `src/prefill/mmq/instances/mmq_q2_0.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_q2_k.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_q3_k.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_q4_k.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_q5_0.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_q5_1.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_q5_k.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_q6_k.cu` | 7 | none (header added) |
| `src/prefill/mmq/instances/mmq_q8_0.cu` | 7 | none (header added) |

MMQ (`src/prefill/mmq/`, `moe_mmq.cu`) is llama.cpp's ggml-cuda MMQ (commit 3cf03257f219afbe7334045ff7c6a06ac68c627d, Copyright (c)
2023-2026 The ggml authors, MIT) as Basalt carries it; the block types come from `include/basalt/ggml/ggml_common.h` (see above).

Existing headers extended with v0.10.0 helpers (new symbols only):

- `include/basalt/kernels/q8_1_finite.hpp`: `q8_group`, `q8_group_quant` (the prompt `kv_append`), includes `<cstdint>` and `f16_bits.hpp`.
- `include/basalt/kernels/packed_byte.hpp`: `packed_u16` (MMQ's tile loaders).

FLE's own files of this stage:

- `include/basalt/core/gpu_mem_info.hpp` (16 lines): stand-in for Basalt's header of the same name (which asks NVML and, for integrated GPUs, the host's RAM): `gpu_mem_info` is `cudaMemGetInfo`.
- `fle/fle_prefill_stubs.cu` (107 lines): `ggml_blck_size` / `ggml_type_size` / `ggml_type_name` (a table over ggml_common.h's block types, llama.cpp's values; hidden, never bound to libggml's functions); stubs for parts not taken.

### Stage 1a: parts not taken, and their stubs

| Basalt part | Licence / reason | Stub in FLE |
|---|---|---|
| `src/models/qwen4exp/kernels/qsa_prompt_union*`, `qsa_topk_part.cu` | NInfer, Apache-2.0 | `qsa_prompt_union_warm` does nothing |
| `src/prefill/moe_fp4*` (NVFP4 prompt experts) | Infernix / NInfer, Apache-2.0; taken later, see "NVFP4 prompt experts" | none any more |
| `src/prefill/moe_mxfp8.cu` (MXFP8 prompt experts) | not needed (no MXFP8 experts in a Tess GGUF) | `mxfp8::plan_blocks`, `quantize_rows`, `swiglu_clamped_quantize`, `run` stop with a message |
| `src/kernels/cpu/ggml/ggml_quants.c` (CPU quantizers) | not needed | the three type functions MMQ uses, in `fle_prefill_stubs.cu` |
| `core/progress.hpp`, `platform/process.hpp`, `platform/dynlib.hpp`, `platform/system.hpp` | engine runtime, not needed | include dropped / `gpu_mem_info.hpp` stand-in |

## Stage 1b (prefill in FLE): the prompt chain

- `src/kernels/cuda/gdn_prompt.cu` (775 lines with the markers): Basalt v0.10.0's chunked GDN of a prompt chunk (gates, conv, the gated delta
  rule in 16-token chunks on the tensor cores), taken unchanged by decision Nr. 1977 between `// ===== BEGIN Apache-2.0 section (Basalt
  gdn_prompt.cu: Infernix chunked GDN, ninfer recurrence) =====` and `// ===== END Apache-2.0 section =====`. Basalt's
  THIRD_PARTY_LICENSES: the chunked formulation adapts Infernix (Ian Ranson and contributors, src/ops/linear_attention/gated_delta_net/
  chunked/), the recurrence (gdn_chunk_kernel, pick_stripe) and the per key head prepare adapt ninfer's recurrence/rtx5090/
  (chunk_recurrence.cuh, plan.cpp, chunk_prepare.cuh). Licensed under the Apache License, Version 2.0
  ([licenses/LICENSE-Apache-2.0](licenses/LICENSE-Apache-2.0)). FLE changed nothing but the header and the markers;
  `gdn_prompt_warm` left `fle_prefill_stubs.cu`.
- `fle/fle_prompt.cu`, `fle/fle_prompt.h` (FLE, MIT): the layer chain over a prompt ubatch's rows (`fle_basalt_prompt_run`), written for FLE's
  weights and caches after Basalt v0.10.0's prompt path (`src/models/qwen4exp/prefill/layer.cpp`, `gdn.cpp`, `qsa.cpp`, `routing.cpp`,
  `expert_mmq.cpp`, `shared_expert.cpp`, `combine.cpp`, `ple.cpp`, MIT); it calls the stage 1a building blocks, `gdn_prompt.cu` and the decode
  kernels already in FLE (kv/q post, indexer append, block scores and top-k, `qsa_dec_attn` over FLE's q8_0 rows).
- `fle/fle_q8.cu`: `idx_cells_write_q8` (the indexer rows of T prompt rows, the rule of `idx_cell_write_q8`).

## Stage 3 (prefill in FLE): the QSA prompt attention

- `fle/fle_prompt_attn.cu`: the query-tile block-union sparse GQA of Basalt v0.10.0 (`src/models/qwen4exp/kernels/qsa_prompt_union.cu`,
  `qsa_prompt_union_tile.cuh`, `qsa_prompt_union_common.cuh`), which Basalt adapted from NInfer
  (`src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/block_union.cu`, `tile.cuh`, `cache.cuh`, `compact.cuh`); Apache License, Version 2.0
  ([licenses/LICENSE-Apache-2.0](licenses/LICENSE-Apache-2.0)), taken by decision Nr. 1977 between `// ===== BEGIN Apache-2.0 section (NInfer
  block-union sparse GQA via Basalt qsa_prompt_union*, adapted for FLE's q8_0 cells) =====` and `// ===== END Apache-2.0 section =====`.
  FLE's changes inside the section: keys and values staged from FLE's q8_0 cache rows (cell = position, 272 bytes a KV head) and decoded to
  FP16 in place of Basalt's paged int8 / FP16 pools; a union cap that holds every block eight queries can select (no split-D fallback, which is
  not taken); FP32 output rows only. After the section, FLE's own (MIT) `vrot_gate_kernel` undoes FLE's V rotation and applies the gate.

## FP8 hyper-connections of the prompt chain

- `src/kernels/cuda/fp8_gemm.cu`, `include/basalt/kernels/fp8_gemm.hpp`, `include/basalt/kernels/fp8_tma/common.cuh`,
  `include/basalt/kernels/fp8_tma/fp8_gemm.cuh`: Basalt v0.10.0's port of NInfer's row-scaled E4M3 TMA GEMM and its activation quantizer
  (ninfer `src/ops/linear/kernels/fp8/fp8_a8.cu`, `fp8_a8_tma_mma.cuh`, `src/ops/common/...`, `src/core/pdl.cuh`); Apache License, Version 2.0
  ([licenses/LICENSE-Apache-2.0](licenses/LICENSE-Apache-2.0)), taken unchanged by decision Nr. 1977 between `// ===== BEGIN Apache-2.0 section
  (NInfer fp8 GEMM via Basalt) =====` and `// ===== END Apache-2.0 section =====` (FLE added only the header lines and the markers).
  Built as the object library `fle-basalt-fp8` for sm_120a (its block-scaled FP8 mma) and linked into `libfle-basalt.so`.
- `fle/fle_prompt.cu` (FLE, MIT) makes the E4M3 copies of the hyper-connection matrices on the device with the rounding of Basalt's
  `hc_fp8` section (`fp8_row_quantize`, itself NInfer's `tools/convert/quantization/fp8_row.py` rule, re-implemented) and calls the stage 1a
  kernels `hc_read_f8` / `gr_up_mix_f8` (the NInfer-derived Apache sections of `kernels_body_hc.inc`).
- `src/prefill/q8_gemm.cu` (MIT, stage 1a): FLE change `from_q8_0_tile_kernel` (21.12.2026), `from_q8_0` as 32-row x 8-block tiles through
  shared memory (16-byte loads and stores, coalesced transposed scales), the same bytes as `from_q8_0_kernel`, which stays for other shapes
  (`FLE_Q8_TILE=0`: always the old kernel).


## Fused int8 prompt experts (FLE)

- `include/basalt/models/qwen4exp/prefill/moe_fused.hpp`, `moe_fused_iq.hpp`, `src/models/qwen4exp/prefill/moe_fused.cu`, `moe_fused_iq.cu`,
  `moe_fused_iq_common.cuh`, `moe_fused_iq_dev.cuh`, `moe_fused_iq_native.cuh`, `moe_fused_iq_v2.cuh`: Basalt v0.10.0's fused int8 prompt experts
  (MIT, Copyright (c) 2026 Jesús Gulfo): the GPU grouping, the int8 activations per token and the v2 kernels that read the raw GGUF blocks into
  the mma fragments. FLE's changes (21.12.2026): Q5_K on the v2 kernels for gate/up and down (`v2_dec` adds the high bit of `qh`; the split
  super-block's even unit carries the 48-byte header, the odd buffer has its own size, the saved header holds the high bits of sub-blocks 4-7 as
  four masks; Q5_K rows must be 16-byte aligned), `Batch::dblob` (down rows of their own: FLE keeps gate, up and down in three tensors) and
  signed `up_off` / `down_off`. Checked with Basalt's `prefill_fused_iq_test`, extended by the pairs `A3B Q4_K / Q5_K` and `A3B Q5_K / Q5_K`.
  Called from `fle/fle_prompt.cu` (`moe_fused`, `FLE_BASALT_PROMPT_FUSED`).
- Further FLE changes to those files (22.12.2026): `Batch::gbase` / `dbase` with row strides, so one launch covers all 256 experts; the Q5_K
  high bits are loaded once per chunk into registers (`qhc`) instead of per k-step; `NativeGeom::acc` / `wrow` let the down kernel add its
  rows, weighted by the router, straight into an FP32 sum (`atomicAdd`, `FLE_BASALT_PROMPT_COMBINE=1`, off by default).
  `NativeGeom::vec` widens those adds to float2 / float4 (lanes swap values by shuffles first; measured slower, `COMBINE=2/4`).
  `NativeGeom::d16` stores the down rows as BF16 (on by default, `FLE_BASALT_PROMPT_D16=0` turns it off; lossy); `fle/fle_prompt.cu` then hands them
  as Basalt's `HcCombine` to the next `hc_read` (or `moe_combine16`), the way Basalt's FP4 path sums its routed experts.
- `src/models/qwen4exp/prefill/kernels_body_moe.inc`, `kernels_body_entry.inc`, `kernels.cu`, `include/.../prefill/kernels.hpp` (Basalt, MIT):
  FLE added `moe_wrow` (router weight per grouped row) and `moe_combine_acc` (FP32 sum plus the gated shared expert to BF16) for that path.

## Decode kernels changed for Tess (22.12.2026)

- `src/kernels/cuda/iq_kernels.cu` (Basalt, MIT): Basalt's own `native_down_sub8_kernel` (four rows a warp) also for Q4_K and Q5_K at 512 x 2048
  (`FLE_DOWN_SUB8`), and FLE's counterpart for gate and up, `native_gu_sub8_kernel` (`FLE_GU_SUB8`, off by default). Same summation order.
- `src/models/qwen4exp/kernels/hc_fused.cu` (Basalt, MIT): FLE's `FLE_HC_PAAR` (a block's first down item brings its up slice's weights along; off by default).
- `fle/fle_shadow.cu` (FLE, MIT): draws of the draft chain with the target's noise (`FLE_WURF`, `include/fle_wurf.h`), the early end of the chain
  (`FLE_WURF_HALT`) and context tokens in the shortlist (`FLE_MTP_VOCAB_KONTEXT`). Coupled sampling for speculative decoding is known from the
  literature (arXiv 2408.07978); the code is FLE's own.

## NVFP4 experts in the decode window (fp4 variant, 25.12.2026)

- `src/kernels/cuda/moe_tile.cu`, `expert_tile.cuh`, `expert_tma.cuh`, `fp4_cvt.cuh`, `include/basalt/kernels/moe_ffn.hpp`, `expert_rows.hpp`: Basalt's
  tensor-core tiles for a decode window's routed experts (Basalt main `3f19e3dc1`, with pull request #4066; MIT, Copyright (c) 2026 Jesús Gulfo).
  `expert_tile.cuh` adapts the tile design of **ingine-batch** (https://github.com/satellitedown/ingine-batch, `batch/moe.cu`, Copyright 2026
  satellitedown), `expert_tma.cuh` the schedule of **NInfer**'s NVFP4 TMA expert kernel (https://github.com/Neroued/ninfer,
  `src/ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/tma.cuh`), both Apache License 2.0
  ([licenses/LICENSE-Apache-2.0](licenses/LICENSE-Apache-2.0)); the sections are marked in the files.
- FLE's changes: the experts stay in FLE's three stacked tensors; their FP32 matrix scales come from a table per layer
  (`include/basalt/kernels/fle_nvfp4_scales.cuh`, FLE, MIT) instead of a tail behind each expert, in the tiles and in `iq_kernels.cu`. `moe_tile.cu` keeps
  the NVFP4 shapes for windows only (no MXFP8, no tensor-parallel width, no peer tier) and throws instead of ending the process.
- `src/kernels/cuda/expert_tma_rest.cuh` (FLE after `expert_tma.cuh`, the same Apache-2.0 section): the pipelined tiles for experts with a second weight
  term, two more bits a weight (`include/basalt/kernels/fle_fp4_rest.hpp`, FLE, MIT). Layers without one keep Basalt's kernels.
- `fle/fle_nvfp4.cu`, `fle_nvfp4.h` (FLE, MIT): the weights, the call from `fle/fle_shadow.cu` and a check against a host computation
  (`FLE_BASALT_NVFP4_TILES`, `_FORM`, `_PDL`, `_CHECK`).

## Two-stage output head of the decode windows (25.12.2026)

- `src/models/qwen4exp/kernels/q80_vhead.cu`, `include/basalt/models/qwen4exp/kernels/q80_vhead.hpp`, `include/basalt/kernels/q80p.cuh`, `q80p_dot.cuh`: Basalt main
  `3f19e3dc1` (v0.11.0 plus pull request #4119; MIT, Copyright (c) 2026 Jesús Gulfo). FLE's changes: one card and 2048-wide rows only, no exact pass over every row from
  six columns on, the exact rows summed in the order of FLE's `native_q80_mma_kernel` (`row_dot_native`), `q80p_vhead_thresholds`.
- `fle/fle_vhead.h` (FLE, MIT): the planes, the list length and the kept input rows; `fle_basalt_window_rows` gives whole rows on demand (`FLE_BASALT_VHEAD`).

## Dense projections as int8 rows (25.12.2026)

- `src/prefill/i8_gemm.cu`, `include/basalt/prefill/i8_gemm.hpp`, `include/basalt/kernels/i8p.cuh`, `q80p.cuh`: Basalt main `3f19e3dc1` (as in v0.11.0), unchanged. `i8_gemm.cu`
  adapts **NInfer**'s row-scaled A8 TMA GEMM (https://github.com/Neroued/ninfer), Apache License 2.0 ([licenses/LICENSE-Apache-2.0](licenses/LICENSE-Apache-2.0)).
- `src/models/qwen4exp/kernels/dense_sk.cu`: Basalt v0.11.0 (pull requests #3751, #4020); the kernels' shape follows NInfer's sliced-K projections (Apache License 2.0). One FLE
  change, the switch `FLE_BASALT_DENSE_SK`.
- `fle/fle_dense_i8.cu`, `fle_dense_i8.h` (FLE, MIT): the int8 rows, made at load from FLE's own tensors (`FLE_BASALT_DENSE_I8`).
- `fle/fle_dense_fp4.cu`, `fle_dense_fp4.h`, `include/basalt/kernels/fle_fp4_rows.hpp`, `src/models/qwen4exp/kernels/fle_fp4_rows.cuh`, `fle_fp4_dense.cu`, `fle_fp4_dense.hpp` (FLE, MIT):
  dense projections as NVFP4 rows for the decode windows (`FLE_BASALT_DENSE_FP4`). The arithmetic is one more case of `dense_tc.cu`'s `half_sb_terms`; `mid_chain_pr4057.cuh` takes it as a
  projection type and has FLE's prefetch kernel `k_vorab` and the timing-only tile mask at its end.

## FP8 hyper-connection reads of the decode windows (25.12.2026)

- `src/models/qwen4exp/kernels/hc_fp8_mix.cu`, `hc_fp8_mix_io.cuh`, `hc_fp8_mix_encoded.cuh`, `hc_fp8_mix_up.cuh`, `hc_fp8_mix_stream.cuh`, `hc_fp8_mix_internal.hpp`: Basalt main
  `3f19e3dc1` (with pull request #4066), ported by Basalt from **NInfer**'s FP8 gated-residual mix (https://github.com/Neroued/ninfer, commit 85ccbb83), Apache License 2.0
  ([licenses/LICENSE-Apache-2.0](licenses/LICENSE-Apache-2.0)). FLE's changes: BF16 inject rows found by key, windows of at most 16 rows.
- `fle/fle_hc_fp8.cu`, `fle_hc_fp8.h` (FLE, MIT): the E4M3 rows, made at load from FLE's F16 / BF16 tensors (`FLE_BASALT_HC_FP8`).

## NVFP4 prompt experts (the 4-bit recipe)

- `src/prefill/moe_fp4.cu`, `moe_fp4_common.cuh`, `moe_fp4_quant.cuh`, `moe_fp4_tma.cuh`: Basalt v0.10.0's (`cad2bacd`) prompt experts on the
  block-scaled FP4 tensor cores, between `// ===== BEGIN Apache-2.0 section (Infernix grouped NVFP4 GEMM, ninfer NVFP4 expert TMA kernels, via
  Basalt) =====` and `// ===== END Apache-2.0 section =====`. Basalt's THIRD_PARTY_LICENSES: the MMA wrapper and the tile structure adapt Infernix
  (`src/ops/offloaded_sparse_moe/cuda/wide_expert.cuh`, `src/ops/common/mma.cuh`), the TMA kernels adapt ninfer
  (`src/ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/tma.cuh`, `h2048_tma.cu`). Licensed under the Apache License, Version 2.0
  ([licenses/LICENSE-Apache-2.0](licenses/LICENSE-Apache-2.0)). Built as the object library `fle-basalt-promptfp4` for sm_120a.
  FLE's changes: the weights are FLE's three stacked expert tensors (one tensor map per tensor, all experts in one launch) instead of blobs with a
  scale tail, the matrix scales come from a table, the activations may be two FP4 terms in the TMA kernels, errors are exceptions; the grouped
  cp.async GEMMs (`moe_fp4_gemm.cuh`, the kernel of `moe_fp4_batch.cuh`) and the TP form are not taken.
- `src/prefill/moe_fp4_tma_rest.cuh` (FLE after `moe_fp4_tma.cuh`, the same Apache-2.0 section): its kernels with a second FP4 product for the experts
  that carry a second weight term.
- `src/prefill/moe_fp4_tma_kq.cuh` (FLE after `moe_fp4_tma.cuh`, the same Apache-2.0 section): its schedule over Q4_K / Q5_K rows, split into two
  FP4 terms in registers. `include/basalt/prefill/moe_fp4_kq.hpp`, `fle/fle_prompt_kq.cuh` and `tests/test-fle-basalt-fp4-kq.inc` are FLE's own (MIT).
- `fle/fle_prompt_fp4.cuh` (FLE, MIT): the NVFP4 branch of the prompt chain's MoE half, in the step order of Basalt's
  `src/models/qwen4exp/prefill/expert_fp4.cpp` (MIT).

## Prompt selection and attention (FLE 2.2)

- `src/models/qwen4exp/kernels/qsa_topk_part.cu` (Basalt main `1df58a0a`, pull request #3786) and `qsa_select_bf16.cu` (the BF16 part of Basalt's `qsa_select_scores.cuh` and
  `qsa_select_entry.cuh`, pull request #3688): block top-k and BF16 block scores of the prompt path, adapted by Basalt from **NInfer** (https://github.com/Neroued/ninfer,
  `src/ops/softmax_attention/qsa/indexer/{select,score}.cuh`, `indexer/rtx5090/radix.cuh`, `src/ops/softmax_attention/kernels/topk_512.cuh`), Apache License 2.0
  ([licenses/LICENSE-Apache-2.0](licenses/LICENSE-Apache-2.0)); the rest MIT. FLE's changes are in the headers. The tables above still list `qsa_topk_part.cu` as not taken: that was the state of stage 1a.
- `fle/fle_prompt_attn_pair.cuh`: `union_attn_fq8_pair_kernel` from Basalt's `qsa_prompt_union_tile.cuh` with pull request #4021, adapted from NInfer, Apache License 2.0 (marked section); the rest
  FLE, MIT.
- `src/models/qwen4exp/kernels/mid_chain_v11.cu`, `mid_chain_v11.cuh`, `attn_chain_kernel_v11.cuh`, `mid_chain_pr4057.cu`, `mid_chain_pr4057.cuh`, `attn_chain_kernel_pr4057.cuh`: Basalt main
  `3f19e3dc` (as in v0.11.0), the last three with pull request #4057; MIT.

The file tables above describe the state at the time a file was first taken over; later changes are named in the sections, in third_party/basalt/NOTICE and in the git history.

## Pull requests that Basalt had not merged on 26 December 2026

Code from these is in FLE. Basalt's repository is MIT; the authors are: #4057 (0xcrstn), #3740 (woodsonl), #2653 (caocaocaohuahua).

## Notice of ingine-batch

    ingine-batch
    Copyright 2026 satellitedown

    This repository contains ingine (a C++/CUDA inference engine for
    Inkling-2-Mini, in native/) with batched serving of many concurrent requests,
    and benchmark tools (bench/). All of it is licensed under the Apache License,
    Version 2.0 (see LICENSE), except the vendored dependencies listed below,
    which keep their own licenses.

    It is a fork of the ingine in
    https://github.com/satellitedown/inkling-2-mini-abliterated-ingine
    (Apache License 2.0, commit 556acc7), without that repository's abliteration
    tools, abliteration file and installer.

    The model weights are not part of this repository. This license does not
    replace the licenses of downloaded software or model artifacts.

    ingine's C++ engine
    -------------------
    Its device, memory, weight-loading, CUDA-graph and tracing infrastructure, the
    OpenAI-compatible HTTP server and the tokenizer and chat-template pipeline are
    adapted from fngine (Apache License 2.0):
    https://github.com/satellitedown/fngine
    fngine is derived in part from Cinference (commit 383e5db,
    https://github.com/satellitedown/cinference), which is derived from NInfer by
    Neroued and its contributors (https://github.com/Neroued/ninfer), all under
    the Apache License, Version 2.0. Adapted files carry a header of the form
    "Adapted from fngine (github.com/satellitedown/fngine, Apache-2.0) for
    ingine.", and files fngine took from Cinference keep their "Modified for
    fngine from cinference:<path> @ 383e5db. See NOTICE." header. The model
    kernels, the prefill, the DSpark drafter, the speculative decoding loop and the
    batched decoding, drafting and scheduling are written for Inkling-2-Mini; the
    decode kernels are ports of ingine's earlier PyTorch extension kernels.

    Vendored dependencies in native/third_party retain their original copyright
    and license notices:
    - cpp-httplib: native/third_party/cpp-httplib/LICENSE
      Copyright (c) 2017 yhirose; MIT License.
    - libwebp (decoder sources of v1.6.0): native/third_party/libwebp/COPYING
      Copyright (c) 2010, Google Inc.; BSD 3-Clause License, with the additional
      patent grant in native/third_party/libwebp/PATENTS.
    - llama-jinja (llama.cpp's common/jinja, via fngine):
      native/third_party/llama-jinja/LICENSE
      Copyright (c) 2023-2026 The ggml authors; MIT License. Unicode data under
      native/third_party/llama-jinja/UNICODE-LICENSE.
    - nlohmann/json: native/third_party/nlohmann/LICENSE.MIT
      Copyright (c) 2013-2025 Niels Lohmann; MIT License.
    - spdlog: native/third_party/spdlog/LICENSE
      Copyright (c) 2016 - present, Gabi Melman and spdlog contributors; MIT
      License. Its bundled fmt code also retains its own copyright and MIT license
      notices.
    - stb_image: native/third_party/stb/LICENSE (MIT or public domain)
    - utf8proc: native/third_party/utf8proc/LICENSE.md
      Includes the original Public Software Group and subsequent contributor
      notices, along with the Unicode data notices reproduced in that file.

    Model
    -----
    Inkling-2-Mini: https://huggingface.co/thinkingmachines/Inkling-2-Mini
    Thinking Machines, Apache License 2.0. ingine-batch serves its files,
    including the DSpark drafter (mtp.safetensors), unaltered.

    References
    ----------
    - Hugging Face transformers (Apache-2.0), pull request
      https://github.com/huggingface/transformers/pull/51050 (Inkling2Loop): the
      reference model in tools/inkling_ref.py is built on it, and ingine's model
      was checked against it.
    - vLLM (Apache-2.0): ingine's DSpark speculative decoding follows vLLM's
      implementation of the drafter.
    - Strata (https://github.com/Niko1221/Strata): bench/concurrent.py measures
      the "concurrent aggregate tokens/sec" of its benchmark protocol; no Strata
      code is included.
    - NVIDIA: the CUDA components ingine is built with (compiler, runtime,
      cuBLAS) retain NVIDIA's license terms.

    This is an unofficial community project, not an endorsement by or affiliation
    with Thinking Machines, Hugging Face, NVIDIA, the vLLM project or Strata.

FLE uses only the design of its expert tiles (`batch/moe.cu`), through Basalt's `expert_tile.cuh`.
