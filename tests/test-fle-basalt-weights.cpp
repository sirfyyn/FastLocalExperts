// test-fle-basalt-weights (FLE, Basalt port M2d step S1): loads the Tess model through FLE's llama_model, hands FLE's loaded device tensors
// to libfle-basalt.so (fle_basalt_init builds Basalt's weights from them, nothing is read from the GGUF file again), then
//   * prints the device memory the weight builder took (cudaMemGetInfo before / after) and the memory by item,
//   * runs the native_expert_grouped parity of blob layout against FLE's stacked layout on layers 0, 22, 23 and 39,
//   * runs layer 0 once (token FLE_BASALT_TOKEN, default 9707, position 0, state zero) and dumps every stage in the M1 reference format
//     (compare with: python3 /mnt/perf/bolt/basalt-m1/compare_m1.py ...; or byte-wise with cmp).
//
// Usage: FLE_BASALT_LIB=<libfle-basalt.so> FLE_BASALT_OUT=<dir> [FLE_BASALT_TOKEN=9707] test-fle-basalt-weights -m <tess.gguf> --ple <ple.gguf> -ngl 99 -fit off -c 4096 ...
// (the model flags are FLE's usual ones, parsed by common_params_parse).  Run on one GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0); needs the GPU booked.
#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama-model.h"
#include "llama.h"
#include "log.h"

#include <dlfcn.h>

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "fle_basalt.h"

#define NEED(sym)                                                                             \
    sym = (decltype(sym)) dlsym(lib, #sym);                                                   \
    if (!sym) { std::fprintf(stderr, "dlsym %s: %s\n", #sym, dlerror()); return 2; }

extern "C" {
typedef int (*weights_report_t)(fle_basalt_ctx*, char*, size_t);
typedef int (*check_layer0_t)(fle_basalt_ctx*, int32_t, const char*, char*, size_t);
typedef int (*check_parity_t)(fle_basalt_ctx*, int, char*, size_t);
typedef int (*mem_info_t)(int, uint64_t*, uint64_t*);
typedef const char* (*last_error_t)(void);
}

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    const char* lib_path = std::getenv("FLE_BASALT_LIB");
    const char* out_dir = std::getenv("FLE_BASALT_OUT");
    const char* tk = std::getenv("FLE_BASALT_TOKEN");
    if (!lib_path || !out_dir) {
        std::fprintf(stderr, "set FLE_BASALT_LIB and FLE_BASALT_OUT\n");
        return 2;
    }
    const int token = tk ? std::atoi(tk) : 9707;

    void* lib = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "dlopen %s: %s\n", lib_path, dlerror());
        return 2;
    }
    fle_basalt_init_t fle_basalt_init;
    fle_basalt_shutdown_t fle_basalt_shutdown;
    weights_report_t fle_basalt_weights_report;
    check_layer0_t fle_basalt_check_layer0;
    check_parity_t fle_basalt_check_expert_parity;
    mem_info_t fle_basalt_mem_info;
    last_error_t fle_basalt_last_error;
    NEED(fle_basalt_init)
    NEED(fle_basalt_shutdown)
    NEED(fle_basalt_weights_report)
    NEED(fle_basalt_check_layer0)
    NEED(fle_basalt_check_expert_parity)
    NEED(fle_basalt_mem_info)
    NEED(fle_basalt_last_error)

    llama_backend_init();
    llama_numa_init(params.numa);
    params.warmup = false;
    auto llama_init = common_init_from_params(params);
    llama_model* model = llama_init->model();
    if (model == nullptr || llama_init->context() == nullptr) {
        std::fprintf(stderr, "model/context init failed\n");
        return 1;
    }

    // FLE's tensors by name: device pointer, type, shape, bytes
    const auto& tmap = llama_internal_get_tensor_map(model);
    std::vector<fle_basalt_tensor> tv;
    size_t n_host = 0, n_extra = 0;
    for (const auto& kv : tmap) {
        const ggml_tensor* t = kv.second;
        if (t == nullptr || t->data == nullptr || t->buffer == nullptr) continue;
        if (ggml_backend_buffer_is_host(t->buffer)) {
            ++n_host;
            if (kv.first != "token_embd.weight") continue;   // FLE keeps the embedding table on the host: hand over its pointer (not read by the builder)
        }
        if (t->extra != nullptr) {
            ++n_extra;
            continue;
        }
        fle_basalt_tensor f{};
        f.name = kv.first.c_str();
        f.data = t->data;
        f.type = (int32_t) t->type;
        for (int k = 0; k < 4; ++k) f.ne[k] = t->ne[k];
        f.nbytes = ggml_nbytes(t);
        tv.push_back(f);
    }
    std::printf("tensors: %zu in the map, %zu device tensors handed over, %zu host tensors (only token_embd handed over), %zu with extra skipped\n", tmap.size(), tv.size(),
                n_host, n_extra);
    fle_basalt_model_ptrs mp{};
    mp.tensors = tv.data();
    mp.n_tensors = (int64_t) tv.size();

    fle_basalt_hparams hp{};
    hp.n_embd = 2048; hp.n_head = 16; hp.n_gdn_v_head = 32; hp.n_idx_dim = 128; hp.n_ff_exp = 512; hp.n_hc_lowrank = 256;
    hp.n_layer = 40; hp.n_expert = 256; hp.n_expert_used = 8;

    uint64_t free0 = 0, total = 0, free1 = 0, free2 = 0;
    fle_basalt_mem_info(0, &free0, &total);
    std::printf("\nGPU memory with the FLE model loaded (-c %d): free %.1f MiB of %.1f MiB\n", (int) params.n_ctx, free0 / 1048576.0, total / 1048576.0);

    fle_basalt_ctx* ctx = nullptr;
    int rc = fle_basalt_init(&hp, &mp, (int64_t) params.n_ctx, 0, &ctx);
    fle_basalt_mem_info(0, &free1, &total);
    if (rc != FLE_BASALT_OK || ctx == nullptr) {
        std::fprintf(stderr, "fle_basalt_init failed (%d): %s\n", rc, fle_basalt_last_error());
        return 3;
    }
    std::printf("fle_basalt_init: ok; free after the weight builder %.1f MiB => the builder took %.2f MiB [cudaMemGetInfo]\n", free1 / 1048576.0,
                ((double) free0 - (double) free1) / 1048576.0);
    std::vector<char> rep(8192);
    fle_basalt_weights_report(ctx, rep.data(), rep.size());
    std::printf("%s", rep.data());

    int fails = 0;
    char msg[512];
    std::printf("\n== native_expert_grouped parity: blob layout (copy) vs FLE stacked tensors ==\n");
    for (int il : {0, 22, 23, 39}) {
        msg[0] = 0;
        const int r = fle_basalt_check_expert_parity(ctx, il, msg, sizeof(msg));
        std::printf("-> %s [rc %d]\n", msg, r);
        if (r != FLE_BASALT_OK) ++fails;
    }

    std::printf("\n== layer 0 chain (token %d, position 0, state zero) -> %s ==\n", token, out_dir);
    msg[0] = 0;
    const int r0 = fle_basalt_check_layer0(ctx, token, out_dir, msg, sizeof(msg));
    std::printf("-> %s [rc %d]\n", msg, r0);
    if (r0 != FLE_BASALT_OK) ++fails;
    fle_basalt_mem_info(0, &free2, &total);
    std::printf("\nGPU memory after the checks (Basalt kernel modules loaded, check buffers freed): free %.1f MiB => %.2f MiB less than before the builder\n",
                free2 / 1048576.0, ((double) free0 - (double) free2) / 1048576.0);

    fle_basalt_shutdown(ctx);
    std::printf("\n%s (%d failures)\n", fails ? "FAILED" : "PASSED", fails);
    return fails ? 1 : 0;
}
