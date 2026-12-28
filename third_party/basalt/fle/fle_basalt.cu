// fle_basalt.cu - C interface of libfle-basalt.so (FLE code, MIT like the rest of FLE; calls Basalt's kernels).
// Step S0: version, init (shape), real self-test; window/commit/handover are stubs (FLE_BASALT_E_NOT_IMPL).
// Step S1: init builds the weights from FLE's tensors when it gets a tensor table (fle_weights.{h,cu}); checks in fle_check.cu.
#include "fle_basalt.h"
#include "fle_weights.h"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

#define FLE_BASALT_EXPORT extern "C" __attribute__((visibility("default")))

namespace {

namespace q4 = basalt::models::qwen4exp;

void set_msg(char* msg, size_t n, const char* fmt, ...) __attribute__((format(printf, 3, 4)));
void set_msg(char* msg, size_t n, const char* fmt, ...) {
    if (msg == nullptr || n == 0) return;
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, n, fmt, ap);
    va_end(ap);
}

float half_bits_to_float(uint16_t u) { return __half2float(__ushort_as_half(u)); }

}  // namespace

FLE_BASALT_EXPORT int fle_basalt_api_version(void) { return FLE_BASALT_API_VERSION; }

FLE_BASALT_EXPORT const char* fle_basalt_version(void) {
    return "fle-basalt 0.1.0-s2b (Basalt 07bf510c, shape kA3b, CUDA_CC " "120" ")";
}

// One real Basalt kernel: native_quantize_q8_1 on 4 blocks of 32 floats, compared with a host reference.
// block_q8_1 = { half d; half s; int8 qs[32] } = 36 bytes; d = amax / 127, qs = round(x / d), s = sum(x) of the original floats.
FLE_BASALT_EXPORT int fle_basalt_selftest(int gpu, char* msg, size_t msg_len) {
    constexpr int kBlocks = 4, kN = 32 * kBlocks, kBlockBytes = 36;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || gpu < 0 || gpu >= ndev) {
        cudaGetLastError();
        set_msg(msg, msg_len, "selftest: no device %d (found %d)", gpu, ndev);
        return FLE_BASALT_E_CUDA;
    }
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(gpu);
    char dev_name[96] = "?";
    int dev_sms = 0;
    {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, gpu) == cudaSuccess) {
            std::snprintf(dev_name, sizeof(dev_name), "%s", prop.name);
            dev_sms = prop.multiProcessorCount;
        } else {
            cudaGetLastError();
        }
    }

    std::vector<float> x(kN);
    for (int i = 0; i < kN; ++i) {
        const int b = i / 32;
        x[i] = (0.5f + 0.75f * (float) b) * std::sin(0.37f * (float) i + 0.1f) + (i % 7 == 0 ? 0.25f : 0.0f);
    }
    float* dx = nullptr;
    void* dq = nullptr;
    cudaStream_t st = nullptr;
    int rc = FLE_BASALT_OK;
    std::vector<uint8_t> q((size_t) kBlocks * kBlockBytes);
    do {
        if (cudaMalloc((void**) &dx, sizeof(float) * kN) != cudaSuccess) { rc = FLE_BASALT_E_CUDA; break; }
        if (cudaMalloc(&dq, q.size()) != cudaSuccess) { rc = FLE_BASALT_E_CUDA; break; }
        if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) { rc = FLE_BASALT_E_CUDA; break; }
        if (cudaMemcpy(dx, x.data(), sizeof(float) * kN, cudaMemcpyHostToDevice) != cudaSuccess) { rc = FLE_BASALT_E_CUDA; break; }
        cudaMemset(dq, 0xEE, q.size());
        try {   // (the C interface: nothing may be thrown through it)
            basalt::kernels::native_quantize_q8_1(dx, dq, kN, 1, (void*) st);
        } catch (const std::exception& e) {   // e.g. a card of another generation than the kernels were built for
            int cc[2] = {0, 0};
            cudaDeviceGetAttribute(&cc[0], cudaDevAttrComputeCapabilityMajor, gpu);
            cudaDeviceGetAttribute(&cc[1], cudaDevAttrComputeCapabilityMinor, gpu);
            set_msg(msg, msg_len, "selftest: device %d (compute capability %d.%d): %s", gpu, cc[0], cc[1], e.what());
            rc = FLE_BASALT_E_SELFTEST;
            break;
        }
        if (cudaStreamSynchronize(st) != cudaSuccess) { rc = FLE_BASALT_E_CUDA; break; }
        if (cudaMemcpy(q.data(), dq, q.size(), cudaMemcpyDeviceToHost) != cudaSuccess) { rc = FLE_BASALT_E_CUDA; break; }
    } while (false);
    if (rc == FLE_BASALT_E_CUDA) {
        const cudaError_t e = cudaGetLastError();
        set_msg(msg, msg_len, "selftest: CUDA error: %s", cudaGetErrorString(e));
    }
    if (st) cudaStreamDestroy(st);
    if (dx) cudaFree(dx);
    if (dq) cudaFree(dq);
    cudaSetDevice(prev);
    if (rc != FLE_BASALT_OK) return rc;

    int bad = 0;
    float worst = 0.0f;
    for (int b = 0; b < kBlocks; ++b) {
        const uint8_t* p = q.data() + (size_t) b * kBlockBytes;
        uint16_t dbits, sbits;
        std::memcpy(&dbits, p, 2);
        std::memcpy(&sbits, p + 2, 2);
        const int8_t* qs = (const int8_t*) (p + 4);
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float d_ref = amax / 127.0f;
        const float d = half_bits_to_float(dbits);
        if (!(std::fabs(d - d_ref) <= 1e-3f * d_ref + 1e-7f)) ++bad;   // fp16 scale
        float sum = 0.0f;   // Q8_1 keeps the sum of the ORIGINAL float inputs (native_mmvq.hpp), not of the codes
        for (int i = 0; i < 32; ++i) {
            sum += x[b * 32 + i];
            const float back = d * (float) qs[i];
            const float err = std::fabs(back - x[b * 32 + i]);
            worst = std::max(worst, err / (d_ref > 0 ? d_ref : 1.0f));
            if (err > 0.52f * d_ref + 1e-6f) ++bad;
        }
        const float s = half_bits_to_float(sbits);
        if (!(std::fabs(s - sum) <= 2e-3f * std::fabs(sum) + 2e-3f * amax + 1e-6f)) ++bad;
    }
    if (bad != 0) {
        set_msg(msg, msg_len, "selftest: native_quantize_q8_1 wrong (%d violations, worst error %.3f scale steps)", bad, worst);
        return FLE_BASALT_E_SELFTEST;
    }
    set_msg(msg, msg_len, "selftest ok: native_quantize_q8_1 %d blocks on device %d (%s, %d SMs), worst error %.3f of one q8_1 step", kBlocks,
            gpu, dev_name, dev_sms, worst);
    return FLE_BASALT_OK;
}

FLE_BASALT_EXPORT int fle_basalt_init(const fle_basalt_hparams* hp, const fle_basalt_model_ptrs* mp, int64_t n_cells, int gpu,
                                      fle_basalt_ctx** out) {
    if (hp == nullptr || out == nullptr || n_cells < 0 || gpu < 0) return FLE_BASALT_E_ARG;
    *out = nullptr;
    const q4::Shape want{hp->n_embd, hp->n_head, hp->n_gdn_v_head, hp->n_idx_dim, hp->n_ff_exp, hp->n_hc_lowrank};
    if (!(want == q4::kA3b) || hp->n_layer != 40 || hp->n_expert != 256 || hp->n_expert_used != 8) return FLE_BASALT_E_SHAPE;
    // Without this the dispatch kernels silently compute with Flash-Next's widths (M2a, 1).
    q4::active_shape_index_ref() = q4::kA3bShape;
    if (q4::shape_index() != q4::kA3bShape || !(q4::active_shape() == q4::kA3b)) return FLE_BASALT_E_STATE;
    auto* c = new (std::nothrow) fle_basalt_ctx();
    if (c == nullptr) return FLE_BASALT_E_ARG;
    c->gpu = gpu;
    c->n_cells = n_cells;
    c->shape_ref = q4::kA3bShape;
    if (mp != nullptr && mp->n_tensors > 0) {   // S1: Basalt's weights from FLE's tensors
        try {
            c->w = new fle_basalt::Weights(gpu, *mp);
            c->w->build();
            std::fprintf(stderr, "fle-basalt weights: %s\n", c->w->types_line().c_str());   // P3: which types Basalt took (once, at init)
        } catch (const std::exception& e) {
            fle_basalt::set_last_error(e.what());
            delete c->w;
            delete c;
            return FLE_BASALT_E_CUDA;
        }
    }
    *out = c;
    return FLE_BASALT_OK;
}

FLE_BASALT_EXPORT void fle_basalt_shutdown(fle_basalt_ctx* ctx) {
    if (ctx != nullptr) {
        cudaSetDevice(ctx->gpu);
        cudaDeviceSynchronize();   // Basalt's own streams (window, commit beside the draft) are done before their buffers go
        fle_basalt::shadow_free(ctx->sh);
        delete ctx->w;
        delete ctx->wm;
        (void) cudaGetLastError();   // nothing of Basalt's is left for FLE's next error check
    }
    delete ctx;
}

// V2 (Marble): the MTP draft layer from the draft model's tensors (fle_weights.cu: Weights::build_mtp)
FLE_BASALT_EXPORT int fle_basalt_mtp_init(fle_basalt_ctx* ctx, const fle_basalt_model_ptrs* draft) {
    if (ctx == nullptr || draft == nullptr || draft->n_tensors <= 0) return FLE_BASALT_E_ARG;
    if (ctx->wm != nullptr) return FLE_BASALT_E_STATE;
    try {
        ctx->wm = new fle_basalt::Weights(ctx->gpu, *draft);
        ctx->wm->build_mtp();
    } catch (const std::exception& e) {
        fle_basalt::set_last_error(std::string("mtp_init: ") + e.what());
        delete ctx->wm;
        ctx->wm = nullptr;
        return FLE_BASALT_E_CUDA;
    }
    return FLE_BASALT_OK;
}

FLE_BASALT_EXPORT int fle_basalt_window(fle_basalt_ctx* ctx, const fle_basalt_window_args* args) {
    (void) ctx; (void) args;
    return FLE_BASALT_E_NOT_IMPL;
}
FLE_BASALT_EXPORT int fle_basalt_commit(fle_basalt_ctx* ctx, int32_t n_keep) {
    (void) ctx; (void) n_keep;
    return FLE_BASALT_E_NOT_IMPL;
}
FLE_BASALT_EXPORT int fle_basalt_handover_in(fle_basalt_ctx* ctx, int32_t seq, int32_t pos) {
    (void) ctx; (void) seq; (void) pos;
    return FLE_BASALT_E_NOT_IMPL;
}
FLE_BASALT_EXPORT int fle_basalt_handover_out(fle_basalt_ctx* ctx, int32_t seq, int32_t pos) {
    (void) ctx; (void) seq; (void) pos;
    return FLE_BASALT_E_NOT_IMPL;
}
FLE_BASALT_EXPORT int fle_basalt_invalidate(fle_basalt_ctx* ctx, int32_t from_pos) {
    (void) from_pos;
    return ctx == nullptr ? FLE_BASALT_E_ARG : FLE_BASALT_OK;
}
