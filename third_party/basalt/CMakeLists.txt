# libfle-basalt.so: Basalt's Qwen4 (qwen4exp, shape A3B) decode kernels as a separate shared library (FLE_BASALT_DECODE=ON).
#
# Nothing here is linked into libggml-cuda / libllama: Basalt brings its own copy of ggml's block types
# (include/basalt/ggml/ggml_common.h), so a static link would risk duplicate symbols.  The library exports only the C
# interface fle_basalt_* (include/fle_basalt.h); libllama loads it with dlopen() when FLE_BASALT=1 (src/fle-basalt.cpp).
# Flags follow Basalt's own CMakeLists.txt (C++20, CUDA 13, sm_120, --use_fast_math per file); the sources are
# described in NOTICE-basalt.md.

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

if (CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
    message(FATAL_ERROR "FLE_BASALT_DECODE: CUDA ${CMAKE_CUDA_COMPILER_VERSION} found, Basalt's kernels need CUDA 13.0 or newer")
endif()

set(FLE_BASALT_KERNELS src/models/qwen4exp/kernels)
set(FLE_BASALT_KCUDA   src/kernels/cuda)
set(FLE_BASALT_PREFILL src/models/qwen4exp/prefill)

# Stage 1a (prefill in FLE): Basalt v0.10.0's prompt-path building blocks (cad2bacd, MIT), built and linked but not called
# yet.  MMQ (llama.cpp's grouped quantized GEMM) as Basalt builds it: one instance per format, the activation quantizers,
# and the host symbols (Basalt cmake/cpu_prefill_libs.cmake:161-180).
set(FLE_BASALT_MMQ_TYPES q2_0 iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs mxfp4 q8_0 q5_0 q5_1 q2_k q3_k q4_k q5_k q6_k nvfp4)
set(FLE_BASALT_MMQ_FAST src/prefill/moe_mmq.cu src/prefill/mmq/mmq_host.cu src/prefill/mmq/quantize.cu)
foreach(_t IN LISTS FLE_BASALT_MMQ_TYPES)
    list(APPEND FLE_BASALT_MMQ_FAST src/prefill/mmq/instances/mmq_${_t}.cu)
endforeach()
set(FLE_BASALT_PROMPT_SOURCES
    ${FLE_BASALT_PREFILL}/gemm.cu                      # the prompt chunk's dense GEMMs (cuBLAS / cuBLASLt, q8_multi, hc8)
    ${FLE_BASALT_PREFILL}/kernels.cu                   # hc / route / combine / norm_rope / swiglu ... over T rows
    ${FLE_BASALT_KCUDA}/dequant_bf16.cu                # K-quant rows to BF16 / FP16 for cuBLAS
    ${FLE_BASALT_KERNELS}/router_top10.cu              # the prompt route when the warp router does not apply
    src/prefill/q8_gemm.cu                             # Q8_0 x int8 TMA tensor-core GEMM
    src/prefill/i8_gemm.cu                             # int8 rows x int8 TMA tensor-core GEMM (FLE_BASALT_DENSE_I8=1; Apache-2.0 section, NInfer via Basalt)
    ${FLE_BASALT_MMQ_FAST}
    src/prefill/mmq/quantize_swiglu.cu
    fle/fle_prefill_stubs.cu                           # FLE: entry points of the prompt parts not taken (Apache-2.0 / unused)
    ${FLE_BASALT_KCUDA}/gdn_prompt.cu                  # stage 1b: chunked GDN of a prompt chunk (Apache-2.0, Infernix / ninfer via Basalt; Nr. 1977)
    fle/fle_prompt.cu                                  # stage 1b: the layer chain over a prompt ubatch's rows (fle_basalt_prompt_run)
    fle/fle_prompt_rows.cu                             # FLE 2.2: the attention half's q / k / v rows (FP16 queries, BF16 k / v into the cells), the draft layer's h rows
    fle/fle_prompt_attn.cu                             # stage 3: QSA prompt attention, query-tile block union over FLE's q8_0 cells (Apache-2.0 section, Nr. 1977)
    ${FLE_BASALT_PREFILL}/moe_fused.cu                 # FLE: the GPU grouping and int8 activations of Basalt's fused prompt experts
    ${FLE_BASALT_PREFILL}/moe_fused_iq.cu              # FLE: the fused int8 v2 expert kernels on FLE's GGUF blocks (Q4_K, Q5_K added for FLE)
)

set(FLE_BASALT_SOURCES
    # hyper-connection read, mid chain (GDN), dense tensor-core projections
    ${FLE_BASALT_KERNELS}/hc_fused.cu
    ${FLE_BASALT_KERNELS}/hc_fused_a3b.cu
    fle/fle_hc_fp8.cu                                  # the hyper-connection matrices as E4M3 rows, made at load (FLE_BASALT_HC_FP8=1)
    ${FLE_BASALT_KERNELS}/mid_chain.cu
    ${FLE_BASALT_KERNELS}/mid_chain_a3b.cu
    ${FLE_BASALT_KERNELS}/mid_chain_v11.cu            # Basalt v0.11.0's and pull request #4057's GDN middle (FLE_BASALT_MID_KERN)
    ${FLE_BASALT_KERNELS}/mid_chain_pr4057.cu
    ${FLE_BASALT_KERNELS}/fle_fp4_dense.cu            # FLE's own: the attention layers' projections as NVFP4 rows (FLE_BASALT_DENSE_FP4)
    ${FLE_BASALT_KERNELS}/dense_tc.cu
    ${FLE_BASALT_KERNELS}/dense_sk.cu                 # int8-row projections of a decode window (FLE_BASALT_DENSE_I8=1; Apache-2.0 section, NInfer via Basalt)
    ${FLE_BASALT_KCUDA}/gdn_window.cu
    ${FLE_BASALT_KCUDA}/gdn_commit.cu
    # quantized matrix-vector, router, experts
    ${FLE_BASALT_KCUDA}/native_mmvq.cu
    ${FLE_BASALT_KCUDA}/native_bf16.cu
    ${FLE_BASALT_KCUDA}/quantize_act.cu
    ${FLE_BASALT_KCUDA}/iq_kernels.cu
    ${FLE_BASALT_KCUDA}/elementwise.cu
    ${FLE_BASALT_KCUDA}/wait_abort.cu
    ${FLE_BASALT_KERNELS}/native_router.cu
    ${FLE_BASALT_KERNELS}/native_moe.cu
    ${FLE_BASALT_KERNELS}/shared_expert.cu
    ${FLE_BASALT_KERNELS}/s_gemv.cu
    ${FLE_BASALT_KERNELS}/s2_gemv_q8.cu
    # sparse attention (QSA)
    ${FLE_BASALT_KERNELS}/qsa.cu
    ${FLE_BASALT_KERNELS}/qsa_select.cu
    ${FLE_BASALT_KERNELS}/qsa_dec_fused.cu
    ${FLE_BASALT_KERNELS}/qsa_dec_attn.cu
    ${FLE_BASALT_KERNELS}/native_qsa.cu
    ${FLE_BASALT_KERNELS}/native_qsa_indexer.cu
    ${FLE_BASALT_KERNELS}/native_rope.cu
    ${FLE_BASALT_KERNELS}/rope.cu
    # per-layer embedding (PLE) of layer 1: the key/value/conv/norm block and the window post-ops
    ${FLE_BASALT_KERNELS}/ple.cu
    ${FLE_BASALT_KERNELS}/native_ple_postops.cu
    ${FLE_BASALT_KERNELS}/native_gr_norm.cu
    ${FLE_BASALT_KERNELS}/kv_q8.cu
    ${FLE_BASALT_KERNELS}/kv_stream.cu
    # window helper kernels
    ${FLE_BASALT_KERNELS}/verify_kernels.cu
    # sources the kernels above call into (the shape-wide scorer, the generic decode attention, the SM count)
    ${FLE_BASALT_KERNELS}/qsa_select_wide.cu
    ${FLE_BASALT_KERNELS}/qsa_topk_part.cu            # the prompt chain's block top-k as a partitioned radix select (FLE_BASALT_PROMPT_SEL=1|2; Apache-2.0 section, NInfer via Basalt)
    ${FLE_BASALT_KERNELS}/qsa_select_bf16.cu          # the prompt chain's block scores in BF16 MMA (FLE_BASALT_PROMPT_SEL=2; Apache-2.0 section, NInfer via Basalt)
    ${FLE_BASALT_KERNELS}/q80_vhead.cu                # the two-stage Q8_0 output head of the candidate lists (FLE_BASALT_VHEAD=1)
    ${FLE_BASALT_KERNELS}/qsa_decode_attn.cu
    src/core/device_plan.cu
    # FLE's own
    fle/fle_stubs.cu                                   # exl3_*: sources not built, see the file
    fle/fle_basalt.cu                                  # the C interface
    fle/fle_weights.cu                                 # S1: weights from FLE's tensors
    fle/fle_check.cu                                   # S1: checks (layer 0 chain, expert parity)
    fle/fle_shadow.cu                                  # S2a: shadow mode (hand-over kernels, step T = 1)
    fle/fle_q8.cu                                      # S5: FLE's q8_0 indexer rows (write, hand-over), ggml's quantize rule
    fle/fle_dense_i8.cu                                # the dense projections as int8 rows, made at load (FLE_BASALT_DENSE_I8=1)
    fle/fle_dense_fp4.cu                               # the GDN layers' projections as NVFP4 rows for the decode windows (FLE_BASALT_DENSE_FP4)
    ${FLE_BASALT_PROMPT_SOURCES}                       # stage 1a: prompt-path building blocks, not called yet
)

# --use_fast_math only for the files Basalt builds with it (Basalt CMakeLists.txt:918-940)
set(FLE_BASALT_FAST_MATH
    ${FLE_BASALT_KCUDA}/native_mmvq.cu
    ${FLE_BASALT_KERNELS}/q80_vhead.cu                # as Basalt builds it (cmake/core_libs.cmake): native_mmvq's arithmetic
    ${FLE_BASALT_KCUDA}/native_bf16.cu
    ${FLE_BASALT_KERNELS}/native_moe.cu
    ${FLE_BASALT_KERNELS}/native_router.cu
    ${FLE_BASALT_KERNELS}/native_qsa.cu
    ${FLE_BASALT_KERNELS}/native_rope.cu
    ${FLE_BASALT_KERNELS}/native_ple_postops.cu
    ${FLE_BASALT_KERNELS}/native_gr_norm.cu
    ${FLE_BASALT_KERNELS}/native_qsa_indexer.cu
    ${FLE_BASALT_KERNELS}/qsa_dec_fused.cu
    fle/fle_q8.cu                                      # S5: like ggml-cuda (-use_fast_math), so the q8_0 rounding is ggml's
    fle/fle_prompt_rows.cu                             # as qsa_dec_fused.cu, whose code it repeats
)
foreach(_f IN LISTS FLE_BASALT_FAST_MATH)
    set_source_files_properties(${_f} PROPERTIES COMPILE_OPTIONS "--use_fast_math")
endforeach()
# stage 1a: MMQ as Basalt builds it (--use_fast_math on the kernel files, --extended-lambda on all of MMQ)
foreach(_f IN LISTS FLE_BASALT_MMQ_FAST)
    set_source_files_properties(${_f} PROPERTIES COMPILE_OPTIONS "--use_fast_math;--extended-lambda")
endforeach()
set_source_files_properties(src/prefill/mmq/quantize_swiglu.cu PROPERTIES COMPILE_OPTIONS "--extended-lambda")
# the fused prompt experts as Basalt builds them (cmake/cpu_prefill_libs.cmake: --extended-lambda -use_fast_math)
set_source_files_properties(${FLE_BASALT_PREFILL}/moe_fused.cu ${FLE_BASALT_PREFILL}/moe_fused_iq.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math;--extended-lambda")

# FP8 hyper-connections of the prompt chain: NInfer's row-scaled E4M3 TMA GEMM (Apache-2.0, Nr. 1977) uses the block-scaled FP8 mma, which needs
# the a-variant of the architecture (Basalt builds it for sm_120a too): its own object library, linked into the one shared library
add_library(fle-basalt-fp8 OBJECT ${FLE_BASALT_KCUDA}/fp8_gemm.cu)
set_target_properties(fle-basalt-fp8 PROPERTIES
    CXX_STANDARD 20 CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES 120a CUDA_RUNTIME_LIBRARY Shared
    CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON POSITION_INDEPENDENT_CODE ON)
target_include_directories(fle-basalt-fp8 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(fle-basalt-fp8 PRIVATE BASALT_CUDA_CC=120)
target_sources(fle-basalt-fp8 PRIVATE ${FLE_BASALT_KERNELS}/hc_fp8_mix.cu)   # the decode windows' FP8 hyper-connection read (FLE_BASALT_HC_FP8=1; Apache-2.0, NInfer via Basalt)
target_compile_options(fle-basalt-fp8 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)

add_library(fle-basalt SHARED ${FLE_BASALT_SOURCES} $<TARGET_OBJECTS:fle-basalt-fp8>)

set_target_properties(fle-basalt PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES 120          # Basalt's main kernels: sm_120 (the NVFP4 sm_120a kernels are not built)
    CUDA_RUNTIME_LIBRARY Shared     # the same libcudart.so as ggml-cuda
    CXX_VISIBILITY_PRESET hidden
    CUDA_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON
    LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/fle_basalt.version
)

target_include_directories(fle-basalt
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/include)          # fle_basalt.h

target_compile_definitions(fle-basalt PRIVATE BASALT_CUDA_CC=120)
target_compile_options(fle-basalt PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>)

# fp4 variant: the decode window's NVFP4 experts on tensor cores (moe_tile.cu); the E2M1 codes convert with cvt.rn.f16x2.e2m1x2, which NVIDIA's PTX ISA
# supports on the architecture- and family-specific targets only (sm_120a, sm_120f), not on sm_120: its own object library, like fle-basalt-fp8
add_library(fle-basalt-fp4-tiles OBJECT ${FLE_BASALT_KCUDA}/moe_tile.cu)
set_target_properties(fle-basalt-fp4-tiles PROPERTIES
    CXX_STANDARD 20 CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES 120a CUDA_RUNTIME_LIBRARY Shared
    CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON POSITION_INDEPENDENT_CODE ON)
target_include_directories(fle-basalt-fp4-tiles PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(fle-basalt-fp4-tiles PRIVATE BASALT_CUDA_CC=120)
target_compile_options(fle-basalt-fp4-tiles PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
target_sources(fle-basalt PRIVATE $<TARGET_OBJECTS:fle-basalt-fp4-tiles> ${CMAKE_CURRENT_SOURCE_DIR}/fle/fle_nvfp4.cu)

# only fle_basalt_* leaves the library
target_link_options(fle-basalt PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/fle_basalt.version"
    "LINKER:--no-undefined")
target_link_libraries(fle-basalt PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt ${CMAKE_DL_LIBS} Threads::Threads)   # cuBLAS(Lt): stage 1a prompt GEMMs

# NVFP4 prompt experts (src/prefill/moe_fp4.cu, Apache-2.0 sections: Infernix, ninfer): mma.sync with .kind::mxf4nvf4 / .block_scale / .scale_vec::4X and
# the .e2m1 conversions need target sm_120a (PTX ISA, "Target ISA Notes" of mma), so an object library like fle-basalt-fp8.  No fast math (as upstream).
add_library(fle-basalt-promptfp4 OBJECT src/prefill/moe_fp4.cu)
set_target_properties(fle-basalt-promptfp4 PROPERTIES
    CXX_STANDARD 20 CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES 120a CUDA_RUNTIME_LIBRARY Shared
    CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON POSITION_INDEPENDENT_CODE ON)
target_include_directories(fle-basalt-promptfp4 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(fle-basalt-promptfp4 PRIVATE BASALT_CUDA_CC=120)
target_compile_options(fle-basalt-promptfp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
target_sources(fle-basalt PRIVATE $<TARGET_OBJECTS:fle-basalt-promptfp4>)
if (LLAMA_BUILD_TESTS)
# the FP4 expert kernels on synthetic experts against CPU references (needs a GPU, no model); --bench: us a layer at 4 and 8 bit activations
add_executable(test-fle-basalt-fp4 ${CMAKE_SOURCE_DIR}/tests/test-fle-basalt-fp4.cpp $<TARGET_OBJECTS:fle-basalt-promptfp4> $<TARGET_OBJECTS:fle-basalt-fp4-tiles>)
target_include_directories(test-fle-basalt-fp4 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(test-fle-basalt-fp4 PRIVATE CUDA::cudart ${CMAKE_DL_LIBS} Threads::Threads)
# the K-quant part compares with today's int8 prompt experts (their COMPILE_OPTIONS are set above, per source file)
target_sources(test-fle-basalt-fp4 PRIVATE ${FLE_BASALT_PREFILL}/moe_fused.cu ${FLE_BASALT_PREFILL}/moe_fused_iq.cu)
target_include_directories(test-fle-basalt-fp4 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(test-fle-basalt-fp4 PRIVATE BASALT_CUDA_CC=120)
target_compile_options(test-fle-basalt-fp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
set_target_properties(test-fle-basalt-fp4 PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES 120 CUDA_RUNTIME_LIBRARY Shared)
set_target_properties(test-fle-basalt-fp4 PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON LINKER_LANGUAGE CXX)
endif()

# The test programs below are dev tools (they need a GPU and a model): built only with LLAMA_BUILD_TESTS, so a release
# build (fle-binaries.yml, tests off) ships libfle-basalt.so alone.
if (LLAMA_BUILD_TESTS)
# FLE 2.2: the prompt chain's selection and row kernels against the ones they replace (synthetic rows, needs a GPU, no model)
target_sources(fle-basalt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/fle/fle_prompt_selftest.cu)
add_executable(test-fle-basalt-prompt ${CMAKE_SOURCE_DIR}/tests/test-fle-basalt-prompt.cpp)
target_link_libraries(test-fle-basalt-prompt PRIVATE ${CMAKE_DL_LIBS})
add_dependencies(test-fle-basalt-prompt fle-basalt)
set_target_properties(test-fle-basalt-prompt PROPERTIES CXX_STANDARD 17)
# ... the hyper-connection slices, their walking kernels and the experts' E4M3 rows (synthetic rows, needs a GPU, no model)
target_sources(fle-basalt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/fle/fle_prompt_slices_selftest.cu)
add_executable(test-fle-basalt-slices ${CMAKE_SOURCE_DIR}/tests/test-fle-basalt-slices.cpp)
target_link_libraries(test-fle-basalt-slices PRIVATE ${CMAKE_DL_LIBS})
add_dependencies(test-fle-basalt-slices fle-basalt)
set_target_properties(test-fle-basalt-slices PROPERTIES CXX_STANDARD 17)
# FLE 2.2: states of checkpoints inside a prompt chunk, BF16 prompt rows (synthetic rows, needs a GPU, no model)
target_sources(fle-basalt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/fle/fle_prompt_save_selftest.cu)
add_executable(test-fle-basalt-save ${CMAKE_SOURCE_DIR}/tests/test-fle-basalt-save.cpp)
target_link_libraries(test-fle-basalt-save PRIVATE ${CMAKE_DL_LIBS})
add_dependencies(test-fle-basalt-save fle-basalt)
set_target_properties(test-fle-basalt-save PROPERTIES CXX_STANDARD 17)
# test program: loads the library with dlopen and runs fle_basalt_selftest() (needs a GPU)
add_executable(test-fle-basalt ${CMAKE_SOURCE_DIR}/tests/test-fle-basalt.cpp)
target_include_directories(test-fle-basalt PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(test-fle-basalt PRIVATE ${CMAKE_DL_LIBS})
add_dependencies(test-fle-basalt fle-basalt)
set_target_properties(test-fle-basalt PROPERTIES CXX_STANDARD 17)

# S1: loads the model through FLE's llama_model, builds Basalt's weights from its device tensors, runs the parity and layer-0 checks
add_executable(test-fle-basalt-weights ${CMAKE_SOURCE_DIR}/tests/test-fle-basalt-weights.cpp)
target_include_directories(test-fle-basalt-weights PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test-fle-basalt-weights PRIVATE llama-common llama ggml ${CMAKE_DL_LIBS})
add_dependencies(test-fle-basalt-weights fle-basalt)
set_target_properties(test-fle-basalt-weights PROPERTIES CXX_STANDARD 17)

# V2 (Marble): loads the MTP v2 draft file through FLE's llama_model, builds the draft layer (fle_basalt_mtp_init), runs fle_basalt_check_mtp
add_executable(test-fle-basalt-mtp ${CMAKE_SOURCE_DIR}/tests/test-fle-basalt-mtp.cpp)
target_include_directories(test-fle-basalt-mtp PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test-fle-basalt-mtp PRIVATE llama-common llama ggml ${CMAKE_DL_LIBS})
add_dependencies(test-fle-basalt-mtp fle-basalt)
set_target_properties(test-fle-basalt-mtp PROPERTIES CXX_STANDARD 17)
endif()
