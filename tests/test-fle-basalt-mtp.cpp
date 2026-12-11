// test-fle-basalt-mtp (FLE, Marble V2a): loads the MTP v2 draft file through FLE's llama_model (only that file), hands its device tensors to
// libfle-basalt.so (fle_basalt_mtp_init builds the draft layer: hc8 from Q8_0, eh_proj halves, router BF16, Q8_0 experts stacked in place), then
//   * prints the device memory the builder took and the memory by item,
//   * runs fle_basalt_check_mtp: hc8 codes/scales against the Q8_0 source, expert parity blob vs stacked, experts against a host reference.
//
// Usage: FLE_BASALT_LIB=<libfle-basalt.so> test-fle-basalt-mtp -m <tess-...-mtp-v2-Q8_0.gguf> -ngl 99 -fit off -c 512
// Run on one GPU (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0); needs the GPU booked.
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
typedef int (*mtp_init_t)(fle_basalt_ctx*, const fle_basalt_model_ptrs*);
typedef int (*check_mtp_t)(fle_basalt_ctx*, char*, size_t);
typedef int (*mem_info_t)(int, uint64_t*, uint64_t*);
typedef const char* (*last_error_t)(void);
typedef int (*api_version_t)(void);
}

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    const char* lib_path = std::getenv("FLE_BASALT_LIB");
    if (!lib_path) {
        std::fprintf(stderr, "set FLE_BASALT_LIB\n");
        return 2;
    }
    void* lib = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "dlopen %s: %s\n", lib_path, dlerror());
        return 2;
    }
    fle_basalt_init_t fle_basalt_init;
    fle_basalt_shutdown_t fle_basalt_shutdown;
    weights_report_t fle_basalt_weights_report;
    mtp_init_t fle_basalt_mtp_init;
    check_mtp_t fle_basalt_check_mtp;
    mem_info_t fle_basalt_mem_info;
    last_error_t fle_basalt_last_error;
    api_version_t fle_basalt_api_version;
    NEED(fle_basalt_init)
    NEED(fle_basalt_shutdown)
    NEED(fle_basalt_weights_report)
    NEED(fle_basalt_mtp_init)
    NEED(fle_basalt_check_mtp)
    NEED(fle_basalt_mem_info)
    NEED(fle_basalt_last_error)
    NEED(fle_basalt_api_version)
    if (fle_basalt_api_version() != FLE_BASALT_API_VERSION) {
        std::fprintf(stderr, "library API version %d, header %d\n", fle_basalt_api_version(), FLE_BASALT_API_VERSION);
        return 2;
    }

    llama_backend_init();
    llama_numa_init(params.numa);
    llama_model_params mparams = common_model_params_to_llama(params);
    mparams.load_mtp = true;   // the draft file: blk.40 (nextn) is loaded only as an MTP draft (common.cpp: --spec-type draft-mtp)
    llama_model* model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (model == nullptr) {
        std::fprintf(stderr, "draft model load failed: %s\n", params.model.path.c_str());
        return 1;
    }
    const auto& tmap = llama_internal_get_tensor_map(model);
    std::vector<fle_basalt_tensor> tv;
    size_t n_host = 0, n_extra = 0;
    for (const auto& kv : tmap) {
        const ggml_tensor* t = kv.second;
        if (t == nullptr || t->data == nullptr || t->buffer == nullptr) continue;
        if (ggml_backend_buffer_is_host(t->buffer)) {
            ++n_host;
            if (kv.first != "token_embd.weight") continue;   // the embedding table stays on the host: hand over its pointer only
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
    std::printf("draft tensors: %zu in the map, %zu handed over, %zu on the host, %zu with extra skipped\n", tmap.size(), tv.size(), n_host, n_extra);
    fle_basalt_model_ptrs mp{};
    mp.tensors = tv.data();
    mp.n_tensors = (int64_t) tv.size();

    fle_basalt_hparams hp{};
    hp.n_embd = 2048; hp.n_head = 16; hp.n_gdn_v_head = 32; hp.n_idx_dim = 128; hp.n_ff_exp = 512; hp.n_hc_lowrank = 256;
    hp.n_layer = 40; hp.n_expert = 256; hp.n_expert_used = 8;
    fle_basalt_ctx* ctx = nullptr;
    int rc = fle_basalt_init(&hp, nullptr, 0, 0, &ctx);   // no main weights: only the draft layer is built
    if (rc != FLE_BASALT_OK || ctx == nullptr) {
        std::fprintf(stderr, "fle_basalt_init failed (%d): %s\n", rc, fle_basalt_last_error());
        return 3;
    }
    uint64_t free0 = 0, total = 0, free1 = 0;
    fle_basalt_mem_info(0, &free0, &total);
    rc = fle_basalt_mtp_init(ctx, &mp);
    fle_basalt_mem_info(0, &free1, &total);
    if (rc != FLE_BASALT_OK) {
        std::fprintf(stderr, "fle_basalt_mtp_init failed (%d): %s\n", rc, fle_basalt_last_error());
        return 3;
    }
    std::printf("fle_basalt_mtp_init: ok; the builder took %.2f MiB [cudaMemGetInfo]\n", ((double) free0 - (double) free1) / 1048576.0);
    std::vector<char> rep(8192);
    fle_basalt_weights_report(ctx, rep.data(), rep.size());
    std::printf("%s", rep.data());
    char msg[512] = {0};
    std::printf("\n== check_mtp ==\n");
    rc = fle_basalt_check_mtp(ctx, msg, sizeof(msg));
    std::printf("-> %s [rc %d]\n", msg, rc);
    fle_basalt_shutdown(ctx);
    llama_model_free(model);
    std::printf("\n%s\n", rc == FLE_BASALT_OK ? "PASSED" : "FAILED");
    return rc == FLE_BASALT_OK ? 0 : 1;
}
