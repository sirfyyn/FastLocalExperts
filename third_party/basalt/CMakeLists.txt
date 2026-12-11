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

set(FLE_BASALT_SOURCES
    # hyper-connection read, mid chain (GDN), dense tensor-core projections
    ${FLE_BASALT_KERNELS}/hc_fused.cu
    ${FLE_BASALT_KERNELS}/hc_fused_a3b.cu
    ${FLE_BASALT_KERNELS}/hc_fp8_mix_stub.cu          # FLE: stand-in for hc_fp8_mix.cu (Apache-derived, not built)
    ${FLE_BASALT_KERNELS}/mid_chain.cu
    ${FLE_BASALT_KERNELS}/mid_chain_a3b.cu
    ${FLE_BASALT_KERNELS}/dense_tc.cu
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
    ${FLE_BASALT_KERNELS}/qsa_decode_attn.cu
    src/core/device_plan.cu
    # FLE's own
    fle/fle_stubs.cu                                   # dense_sk, exl3_*: sources not built, see the file
    fle/fle_basalt.cu                                  # the C interface
    fle/fle_weights.cu                                 # S1: weights from FLE's tensors
    fle/fle_check.cu                                   # S1: checks (layer 0 chain, expert parity)
    fle/fle_shadow.cu                                  # S2a: shadow mode (hand-over kernels, step T = 1)
    fle/fle_q8.cu                                      # S5: FLE's q8_0 indexer rows (write, hand-over), ggml's quantize rule
)

# --use_fast_math only for the files Basalt builds with it (Basalt CMakeLists.txt:918-940)
set(FLE_BASALT_FAST_MATH
    ${FLE_BASALT_KCUDA}/native_mmvq.cu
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
)
foreach(_f IN LISTS FLE_BASALT_FAST_MATH)
    set_source_files_properties(${_f} PROPERTIES COMPILE_OPTIONS "--use_fast_math")
endforeach()

add_library(fle-basalt SHARED ${FLE_BASALT_SOURCES})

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

# only fle_basalt_* leaves the library
target_link_options(fle-basalt PRIVATE
    "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/fle_basalt.version"
    "LINKER:--no-undefined")
target_link_libraries(fle-basalt PRIVATE CUDA::cudart ${CMAKE_DL_LIBS} Threads::Threads)

# The test programs below are dev tools (they need a GPU and a model): built only with LLAMA_BUILD_TESTS, so a release
# build (fle-binaries.yml, tests off) ships libfle-basalt.so alone.
if (LLAMA_BUILD_TESTS)
# test program: loads the library with dlopen and runs fle_basalt_selftest() (needs a GPU; book it on Titan)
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
