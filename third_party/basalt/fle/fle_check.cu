// fle_check.cu - FLE code (MIT like the rest of FLE), M2d step S1: checks of the weight builder, exported as fle_basalt_check_*.
//
//  fle_basalt_check_layer0     runs layer 0 once with Basalt's kernels on the weights built from FLE's tensors (T = 1, one token, position 0,
//                              state zero) and dumps every stage in the format of the M1 reference (name.bin + meta.jsonl).
//  fle_basalt_check_expert_parity   native_expert_grouped on the same experts in blob layout (a copy) and in FLE's stacked layout (patch b1):
//                              the outputs must be bit-identical.
//
// The chain is Basalt's call sequence of record_layer.cpp / record_moe.cpp @ 07bf510c (MIT, Copyright (c) 2026 Jesús Gulfo; originated in
// Strata, MIT), as set up by the M1 test program m1_layer0 of the Basalt port (every kernel is Basalt's).
#include "fle_weights.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#define FLE_BASALT_EXPORT extern "C" __attribute__((visibility("default")))

namespace K = basalt::kernels;
using namespace fle_basalt;

namespace {

constexpr int N = 2048, HC = 4, D = N * HC, LR = 256, NE = 256, KT = 8, S = 128, HV = 32, HK = 16, C = 8192, ZV = 4096;
constexpr float EPS = 1e-6f;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void gsync(const char* what) {
    ck(cudaGetLastError(), what);
    ck(cudaDeviceSynchronize(), what);
}

// device buffers of a check, freed at the end
struct Bufs {
    std::vector<void*> p;
    ~Bufs() {
        for (void* x : p) cudaFree(x);
    }
    template <class T>
    T* alloc(size_t n) {
        void* d = nullptr;
        ck(cudaMalloc(&d, n * sizeof(T) + 64), "cudaMalloc");
        ck(cudaMemset(d, 0, n * sizeof(T) + 64), "cudaMemset");
        p.push_back(d);
        return (T*) d;
    }
};

void init_once() {
    static bool done = false;
    if (done) return;
    K::hc_fused_init();
    K::mid_chain_init();
    done = true;
}

struct Dumper {
    std::string dir;
    FILE* meta = nullptr;
    explicit Dumper(const std::string& d) : dir(d) {
        std::filesystem::create_directories(dir);
        meta = std::fopen((dir + "/meta.jsonl").c_str(), "w");
        if (!meta) throw std::runtime_error("cannot write " + dir + "/meta.jsonl");
    }
    ~Dumper() {
        if (meta) std::fclose(meta);
    }
    void put(const char* name, const void* dev, size_t n, const char* type, std::vector<long> ne) {
        gsync(name);
        std::vector<uint8_t> h(n * 4);
        ck(cudaMemcpy(h.data(), dev, n * 4, cudaMemcpyDeviceToHost), name);
        FILE* f = std::fopen((dir + "/" + name + ".bin").c_str(), "wb");
        if (!f) throw std::runtime_error(std::string("cannot write ") + name);
        std::fwrite(h.data(), 1, h.size(), f);
        std::fclose(f);
        std::fprintf(meta, "{\"name\": \"%s\", \"type\": \"%s\", \"ne\": [", name, type);
        for (size_t i = 0; i < ne.size(); ++i) std::fprintf(meta, "%s%ld", i ? ", " : "", ne[i]);
        std::fprintf(meta, "]}\n");
        std::fflush(meta);
        if (std::strcmp(type, "f32") == 0) {
            const float* v = (const float*) h.data();
            double s = 0, a = 0;
            for (size_t i = 0; i < n; ++i) {
                s += (double) v[i] * v[i];
                a = std::max(a, (double) std::fabs(v[i]));
            }
            std::printf("  dump %-14s n=%zu  norm %.6g  max|x| %.6g  [0..3] %.6g %.6g %.6g\n", name, n, std::sqrt(s), a, v[0], n > 1 ? v[1] : 0.f,
                        n > 2 ? v[2] : 0.f);
        } else {
            const int32_t* v = (const int32_t*) h.data();
            std::printf("  dump %-14s i32:", name);
            for (size_t i = 0; i < n; ++i) std::printf(" %d", v[i]);
            std::printf("\n");
        }
    }
};

thread_local std::string g_msg;

int fail(char* msg, size_t n, const std::string& s) {
    if (msg && n) std::snprintf(msg, n, "%s", s.c_str());
    return FLE_BASALT_E_CUDA;
}

}  // namespace

FLE_BASALT_EXPORT int fle_basalt_check_layer0(fle_basalt_ctx* ctx, int32_t token, const char* out_dir, char* msg, size_t msg_len) {
    if (ctx == nullptr || ctx->w == nullptr || out_dir == nullptr) return FLE_BASALT_E_ARG;
    try {
        ck(cudaSetDevice(ctx->gpu), "cudaSetDevice");
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, ctx->gpu), "props");
        std::printf("check_layer0: %s (%d SM), token %d, output %s\n", prop.name, prop.multiProcessorCount, token, out_dir);
        init_once();
        if (!K::hc_fused_supported()) return fail(msg, msg_len, "hc_fused_supported() = false");
        const Layer& L = ctx->w->layers[0];
        if (L.il != 0 || L.qsa) return fail(msg, msg_len, "layer 0 not built (or not a GDN layer)");
        const Head& E = ctx->w->head;
        if (E.embd == nullptr && E.embd_host == nullptr) return fail(msg, msg_len, "token_embd not set (head not built)");
        cudaStream_t s;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        Bufs b;

        int32_t* d_tok = b.alloc<int32_t>(8);
        ck(cudaMemcpy(d_tok, &token, 4, cudaMemcpyHostToDevice), "tok");
        float *emb = b.alloc<float>(N), *R = b.alloc<float>(D), *inj = b.alloc<float>(HC), *inj2 = b.alloc<float>(HC), *inj3 = b.alloc<float>(HC);
        float *mixed = b.alloc<float>(N), *mixed2 = b.alloc<float>(N), *mixed3 = b.alloc<float>(N);
        float *lo = b.alloc<float>(LR), *rs = b.alloc<float>(HC), *xn = b.alloc<float>(D), *bo = b.alloc<float>(N);
        const size_t xq_bytes = (size_t) (ZV / 32) * 36 * 8 + 4096;
        void* xq = b.alloc<uint8_t>(xq_bytes);
        float *qkv = b.alloc<float>(C * 8), *hh = b.alloc<float>(C * 8), *gate = b.alloc<float>(HV * 8), *beta = b.alloc<float>(HV * 8),
              *z = b.alloc<float>(ZV * 8);
        const size_t gdn_floats = (size_t) S * HV * S + (size_t) C * 3;
        float* state = b.alloc<float>(gdn_floats);
        float *logits = b.alloc<float>(NE), *sh_g = b.alloc<float>(8), *wts = b.alloc<float>(KT * 8);
        int32_t* ids = b.alloc<int32_t>(KT * 8);
        const long long capx = 8 * KT;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const size_t plan_i32 = (size_t) (ptr_off + 4 * capx + (capx + 1) + 1);
        int32_t* plan = b.alloc<int32_t>(plan_i32 + 16);
        uint32_t* plan_err = b.alloc<uint32_t>(16);
        float *parts = b.alloc<float>((size_t) KT * N * 8), *shared = b.alloc<float>(N * 8), *moe_out = b.alloc<float>(N * 8);
        float *sh_gate = b.alloc<float>(512 * 8), *sh_up = b.alloc<float>(512 * 8);
        void* nat_xq = b.alloc<uint8_t>((size_t) (N / 32) * 36 * 8);
        const K::NativeExpertLayout& EL = L.experts.L;
        void* scratch = b.alloc<uint8_t>(K::native_expert_scratch_bytes(EL, KT * 8));

        Dumper dump(out_dir);

        std::printf("\n[1] iq_embed_rows + broadcast_streams\n");
        const void* table = E.embd;
        if (table == nullptr) {   // FLE keeps token_embd on the host: upload the one row as a 1-row table (same dequantizer, test only)
            uint8_t* row = b.alloc<uint8_t>(E.embd_row_bytes);
            ck(cudaMemcpy(row, (const uint8_t*) E.embd_host + (size_t) token * E.embd_row_bytes, E.embd_row_bytes, cudaMemcpyHostToDevice), "embd row");
            int32_t zero = 0;
            ck(cudaMemcpy(d_tok, &zero, 4, cudaMemcpyHostToDevice), "tok0");
            table = row;
        }
        if (!K::embed_type_supported(E.embd_type)) return fail(msg, msg_len, std::string("token_embd type ") + type_name(E.embd_type) + " has no iq_embed_rows (check only)");
        K::iq_embed_rows(E.embd_type, table, E.embd_row_bytes, d_tok, 1, N, emb, s);   // P3: FLE's type (Q8_0 on the production quant)
        K::broadcast_streams(emb, R, N, HC, 1, s);
        gsync("embed");

        std::printf("[2] hc_fused_read Attn\n");
        {
            K::HcFusedArgs h;
            h.n_embd = N; h.T = 1; h.R = R; h.R_out = R; h.apply = false;
            h.bo_prev = bo; h.inj_prev = inj2;
            h.w_norm = L.attn.norm;
            h.w_down = (const uint16_t*) L.attn.down.key; h.w_up = (const uint16_t*) L.attn.up.key; h.w_inject = (const uint16_t*) L.attn.inject.key;
            h.eps = EPS; h.lo = lo; h.rs = rs; h.inject_out = inj; h.mixed = mixed; h.xn = xn; h.xq = xq;
            K::hc_fused_read(h, s);
        }
        gsync("hc_fused_read attn");
        dump.put("attn_mixed", mixed, N, "f32", {N});
        dump.put("attn_inj", inj, HC, "f32", {HC});

        std::printf("[3] mid_chain\n");
        K::MidChainArgs ma;
        ma.T = 1;
        ma.xq = xq;
        ma.wq = L.wq; ma.wz = L.wz; ma.wo = L.wo;
        ma.type_q = L.t_q; ma.type_z = L.t_z; ma.type_o = L.t_o;   // P3
        K::DecRecArgs& ra = ma.rec;
        ra.state = state; ra.qkv = qkv; ra.conv_w = L.conv_w; ra.x = mixed;
        ra.w_alpha = L.w_alpha; ra.w_beta = L.w_beta; ra.dt = L.dt; ra.ssm_a = L.ssm_a; ra.z = z; ra.gamma = L.gamma;
        ra.h = hh; ra.gate = gate; ra.beta = beta; ra.yq = xq;
        ra.C = C; ra.n_embd = N; ra.h_k = HK; ra.h_v = HV; ra.eps = EPS;
        ra.gate_act = K::GdnGate::Sigmoid;
        ma.bo = bo;
        ma.out = K::mid_chain_out_exact(L.t_o, L.wo, ZV, N);
        ma.in_place = true;
        ma.ord = 0;
        const bool mid_ok = K::mid_chain_supported(ma);
        std::printf("    mid_chain_supported = %d, mid_chain_out_exact = %d, ctas = min(SM, 170) = %d\n", (int) mid_ok, (int) ma.out,
                    std::min(prop.multiProcessorCount, 170));
        if (!mid_ok) return fail(msg, msg_len, "mid_chain not supported on this device");
        K::mid_chain(ma, s);
        if (!ma.out) {
            if (K::dense_tc_supported(L.t_o, ZV, N, L.wo)) K::dense_tc(L.t_o, L.wo, xq, bo, ZV, N, 1, s);
            else K::native_mmvq(L.t_o, L.wo, xq, bo, ZV, N, 1, s);
        }
        gsync("mid_chain");
        dump.put("attn_bo", bo, N, "f32", {N});
        dump.put("gdn_state", state, (size_t) S * HV * S, "f32", {S, HV, S});

        std::printf("[4] hc_fused_read FFN (apply)\n");
        {
            K::HcFusedArgs h;
            h.n_embd = N; h.T = 1; h.R = R; h.R_out = R; h.apply = true;
            h.bo_prev = bo; h.inj_prev = inj;
            h.w_norm = L.ffn.norm;
            h.w_down = (const uint16_t*) L.ffn.down.key; h.w_up = (const uint16_t*) L.ffn.up.key; h.w_inject = (const uint16_t*) L.ffn.inject.key;
            h.eps = EPS; h.lo = lo; h.rs = rs; h.inject_out = inj2; h.mixed = mixed2; h.xn = xn;
            K::hc_fused_read(h, s);
        }
        gsync("hc_fused_read ffn");
        dump.put("R_after_attn", R, D, "f32", {N, HC});
        dump.put("ffn_mixed", mixed2, N, "f32", {N});
        dump.put("ffn_inj", inj2, HC, "f32", {HC});

        std::printf("[5] bf16_gemv_fp32_mmvf_pair (router + shexp gate)\n");
        K::bf16_gemv_fp32_mmvf_pair(mixed2, N, L.router, logits, NE, NE, L.shexp_gate, sh_g, 1, 1, N, 1, s);
        gsync("router pair");
        dump.put("logits", logits, NE, "f32", {NE});
        dump.put("sh_g", sh_g, 1, "f32", {1});

        std::printf("[6] native_router_plan (all experts resident, res[e] = e; cache_base = FLE's gate tensor, slot_off[e] = e * g_stride)\n");
        {
            K::ResidentPlanArgs pa;
            pa.res = L.experts.res; pa.n_expert = NE; pa.cache_base = L.experts.gate; pa.slot_off = L.experts.slot_off;
            pa.blob = (long long) L.experts.g_stride; pa.plan = plan; pa.capx = capx; pa.plan_err = plan_err;
            K::native_router_plan(logits, ids, wts, 1, NE, KT, true, pa, s);
        }
        gsync("router plan");
        dump.put("ids", ids, KT, "i32", {KT});
        dump.put("w", wts, KT, "f32", {KT});
        {
            uint32_t err = 0;
            ck(cudaMemcpy(&err, plan_err, 4, cudaMemcpyDeviceToHost), "plan_err");
            std::printf("    plan_err = %u\n", err);
            if (err != 0) return fail(msg, msg_len, "plan_err != 0");
        }

        std::printf("[7] shared_expert_multi\n");
        K::shared_expert_multi(1, mixed2, L.shexp, nullptr, sh_gate, sh_up, sh_g, shared, N, 512, s, nullptr);
        gsync("shared expert");
        dump.put("shared", shared, N, "f32", {N});

        std::printf("[8] quantize_q8_1_rows (nat_xq)\n");
        K::quantize_q8_1_rows(mixed2, 1, N, nat_xq, s);

        std::printf("[9] native_expert_grouped (stacked layout: g_stride %llu, d_delta %zu)\n", (unsigned long long) EL.g_stride, EL.d_delta);
        {
            const int32_t* p_counts = plan;
            const int32_t* p_start = plan + 4;
            const int32_t* p_dst = p_start + capx + 1;
            const int32_t* p_tok = p_dst + capx;
            const unsigned long long* p_ptr = (const unsigned long long*) (plan + ptr_off);
            K::native_expert_grouped(EL, p_ptr, p_start, p_counts, p_dst, p_tok, KT, KT, nat_xq, scratch, parts, s, 0);
        }
        gsync("native_expert_grouped");
        dump.put("parts", parts, (size_t) KT * N, "f32", {N, KT});

        std::printf("[10] native_moe_combine_multi\n");
        K::native_moe_combine_multi(parts, wts, shared, moe_out, N, KT, 1, s);
        gsync("combine");
        dump.put("moe_out", moe_out, N, "f32", {N});

        std::printf("[11] hc_fused_read (apply, bo_prev = combination, inj2_)\n");
        {
            K::HcFusedArgs h;
            h.n_embd = N; h.T = 1; h.R = R; h.R_out = R; h.apply = true;
            h.bo_prev = moe_out; h.inj_prev = inj2;
            h.w_norm = L.attn.norm;
            h.w_down = (const uint16_t*) L.attn.down.key; h.w_up = (const uint16_t*) L.attn.up.key; h.w_inject = (const uint16_t*) L.attn.inject.key;
            h.eps = EPS; h.lo = lo; h.rs = rs; h.inject_out = inj3; h.mixed = mixed3; h.xn = xn;
            K::hc_fused_read(h, s);
        }
        gsync("hc_fused_read last");
        dump.put("R_out", R, D, "f32", {N, HC});
        cudaStreamDestroy(s);
        std::printf("\ndone.\n");
        if (msg && msg_len) std::snprintf(msg, msg_len, "layer 0 chain done, dumps in %s", out_dir);
        return FLE_BASALT_OK;
    } catch (const std::exception& e) {
        return fail(msg, msg_len, std::string("check_layer0: ") + e.what());
    }
}

// ------------------------------------------------------------------------------------------------ expert parity
namespace {

struct Entry {
    int expert;
    std::vector<int> tokens;
};

// one plan on the device: groups [entries]
struct Plan {
    std::vector<unsigned long long> ptr;
    std::vector<int32_t> start, tok, dst;
    int ng = 0, ne = 0;
};

Plan make_plan(const std::vector<Entry>& es, const uint8_t* base, uint64_t stride) {
    Plan p;
    p.start.push_back(0);
    for (const Entry& e : es) {
        p.ptr.push_back((unsigned long long) (uintptr_t) (base + (size_t) e.expert * stride));
        for (int t : e.tokens) {
            p.dst.push_back((int32_t) p.tok.size());
            p.tok.push_back(t);
        }
        p.start.push_back((int32_t) p.tok.size());
    }
    p.ng = (int) es.size();
    p.ne = (int) p.tok.size();
    return p;
}

}  // namespace

namespace {
int expert_parity_impl(fle_basalt_ctx* ctx, const Experts& E, int il, char* msg, size_t msg_len);
}  // namespace

FLE_BASALT_EXPORT int fle_basalt_check_expert_parity(fle_basalt_ctx* ctx, int il, char* msg, size_t msg_len) {
    if (ctx == nullptr || ctx->w == nullptr || il < 0 || il >= kLayers) return FLE_BASALT_E_ARG;
    return expert_parity_impl(ctx, ctx->w->layers[il].experts, il, msg, msg_len);
}

namespace {
int expert_parity_impl(fle_basalt_ctx* ctx, const Experts& E, int il, char* msg, size_t msg_len) {
    try {
        ck(cudaSetDevice(ctx->gpu), "cudaSetDevice");
        init_once();
        if (E.gate == nullptr) return fail(msg, msg_len, "layer not built");
        const int up_arg = E.up_type == E.gu_type ? -1 : E.up_type;
        const K::NativeExpertLayout Lb = K::native_expert_layout(E.gu_type, E.d_type, N, 512, 0.0f, up_arg);   // blob layout
        const K::NativeExpertLayout& Ls = E.L;                                                                  // stacked layout
        const uint64_t stride_b = K::native_expert_stride(E.gu_type, Lb.bytes);
        Bufs b;
        // the blob copy of this layer (gate | up | down per expert), made from FLE's tensors on the device
        uint8_t* blob = b.alloc<uint8_t>((size_t) stride_b * NE);
        ck(cudaMemcpy2D(blob, stride_b, E.gate, E.g_stride, E.g_stride, NE, cudaMemcpyDeviceToDevice), "blob gate");
        ck(cudaMemcpy2D(blob + Lb.up_off, stride_b, E.up, E.u_stride, E.u_stride, NE, cudaMemcpyDeviceToDevice), "blob up");
        ck(cudaMemcpy2D(blob + Lb.down_off, stride_b, E.down, E.d_stride, E.d_stride, NE, cudaMemcpyDeviceToDevice), "blob down");
        if (E.nvfp4)   // Basalt's blob ends in the scales, FLE's stacked tensors have them in a table: both ways must give the same bits
            ck(cudaMemcpy2D(blob + Lb.bytes - 16, stride_b, E.nv_scale, 16, 16, NE, cudaMemcpyDeviceToDevice), "blob scales");
        gsync("blob");
        cudaStream_t s;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        // 8 tokens of pseudo-random activations, as q8_1 rows
        constexpr int NT = 8;
        std::vector<float> xh((size_t) NT * N);
        uint64_t st = 0x9E3779B97F4A7C15ull ^ (uint64_t) il;
        for (float& v : xh) {
            st = st * 6364136223846793005ull + 1442695040888963407ull;
            v = ((float) ((st >> 40) & 0xffffff) / (float) 0x800000 - 1.0f) * (0.5f + (float) ((st >> 20) & 3));
        }
        float* x = b.alloc<float>((size_t) NT * N);
        ck(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x");
        void* xq = b.alloc<uint8_t>((size_t) (N / 32) * 36 * NT);
        K::quantize_q8_1_rows(x, NT, N, xq, s);
        gsync("quantize");

        struct Cfg {
            const char* name;
            std::vector<Entry> es;
        };
        std::vector<Cfg> cfgs;
        cfgs.push_back({"1 group, 1 entry (expert 0)", {{0, {0}}}});
        cfgs.push_back({"5 groups x 1 entry (0, 1, 17, 100, 255)", {{0, {0}}, {1, {1}}, {17, {2}}, {100, {3}}, {255, {4}}}});
        {
            std::vector<Entry> es;
            for (int e : {3, 40, 77, 128, 129, 200, 254, 255}) es.push_back({e, {0, 1, 2, 3}});
            cfgs.push_back({"8 groups x 4 entries (verify window T = 4)", es});
        }
        {
            std::vector<Entry> es;
            for (int i = 0; i < 40; ++i) {
                Entry e;
                e.expert = (i * 6 + (i == 39 ? 21 : 0)) % NE;
                for (int t = 0; t <= i % 4; ++t) e.tokens.push_back((t + i) % NT);
                es.push_back(e);
            }
            cfgs.push_back({"40 groups, 1..4 entries each", es});
        }
        int bad = 0;
        std::string log;
        char line[256];
        for (const Cfg& cfg : cfgs) {
            const Plan pb = make_plan(cfg.es, blob, stride_b);
            const Plan ps = make_plan(cfg.es, E.gate, E.g_stride);
            const int cape = std::max(pb.ne, 1);
            auto run = [&](const K::NativeExpertLayout& L, const Plan& p, std::vector<float>& out) {
                unsigned long long* d_ptr = b.alloc<unsigned long long>(p.ng + 1);
                int32_t* d_start = b.alloc<int32_t>(p.ng + 2);
                int32_t* d_n = b.alloc<int32_t>(4);
                int32_t* d_tok = b.alloc<int32_t>(cape + 1);
                int32_t* d_dst = b.alloc<int32_t>(cape + 1);
                ck(cudaMemcpy(d_ptr, p.ptr.data(), p.ptr.size() * 8, cudaMemcpyHostToDevice), "ptr");
                ck(cudaMemcpy(d_start, p.start.data(), p.start.size() * 4, cudaMemcpyHostToDevice), "start");
                ck(cudaMemcpy(d_n, &p.ng, 4, cudaMemcpyHostToDevice), "n");
                ck(cudaMemcpy(d_tok, p.tok.data(), p.tok.size() * 4, cudaMemcpyHostToDevice), "tok");
                ck(cudaMemcpy(d_dst, p.dst.data(), p.dst.size() * 4, cudaMemcpyHostToDevice), "dst");
                float* d_out = b.alloc<float>((size_t) cape * N);
                void* scratch = b.alloc<uint8_t>(K::native_expert_scratch_bytes(L, cape));
                gsync("alloc/memset before launch");   // the buffers' cudaMemset runs on the legacy stream, the kernels on the non-blocking one
                K::native_expert_grouped(L, d_ptr, d_start, d_n, d_dst, d_tok, p.ng, cape, xq, scratch, d_out, s, 0);
                gsync("native_expert_grouped");
                out.resize((size_t) cape * N);
                ck(cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost), "out");
            };
            std::vector<float> ob, os, on, ob2, os2;
            run(Lb, pb, ob);
            run(Ls, ps, os);
            run(Lb, pb, ob2);
            run(Ls, ps, os2);
            const bool same = std::memcmp(ob.data(), os.data(), ob.size() * 4) == 0;
            {
                size_t nd = 0;
                double mx = 0;
                for (size_t i = 0; i < ob.size(); ++i)
                    if (std::memcmp(&ob[i], &os[i], 4) != 0) {
                        ++nd;
                        mx = std::max(mx, (double) std::fabs(ob[i] - os[i]));
                    }
                std::snprintf(line, sizeof(line), "      [diag] blob vs stacked: %zu of %zu values differ (max abs %.3g); repeat runs: blob %s, stacked %s\n", nd, ob.size(), mx,
                              std::memcmp(ob.data(), ob2.data(), ob.size() * 4) == 0 ? "reproducible" : "NOT reproducible",
                              std::memcmp(os.data(), os2.data(), os.size() * 4) == 0 ? "reproducible" : "NOT reproducible");
                log += line;
                std::fputs(line, stdout);
            }
            double en = 0;
            bool finite = true;
            for (float v : ob) {
                en += (double) v * v;
                finite = finite && std::isfinite(v);
            }
            std::snprintf(line, sizeof(line), "  il %d, %-44s: %s (%d entries, |out|2 = %.4g%s)\n", il, cfg.name, same ? "BIT-IDENTICAL" : "DIFFERENT", pb.ne,
                          std::sqrt(en), finite && en > 0 ? "" : ", EMPTY OR NOT FINITE");
            log += line;
            std::fputs(line, stdout);
            if (!same || !finite || en <= 0) ++bad;
            // negative control (once per layer, on the window config): the stacked pointers without d_delta must NOT give the blob result
            if (Ls.d_delta != 0 && std::strncmp(cfg.name, "8 groups", 8) == 0) {
                K::NativeExpertLayout Lw = Ls;
                Lw.d_delta = 0;
                run(Lw, ps, on);
                const bool differs = std::memcmp(ob.data(), on.data(), ob.size() * 4) != 0;
                std::snprintf(line, sizeof(line), "  il %d, negative control (d_delta forced 0): result %s the blob result (expected: differs)\n", il,
                              differs ? "differs from" : "EQUALS");
                log += line;
                std::fputs(line, stdout);
                if (!differs) ++bad;
            }
        }
        cudaStreamDestroy(s);
        if (msg && msg_len) std::snprintf(msg, msg_len, "expert parity il %d: %s (types %d/%d/%d, g_stride %llu, d_stride %llu, d_delta %zu)", il, bad ? "FAILED" : "ok",
                                         E.gu_type, E.up_type, E.d_type, (unsigned long long) E.g_stride, (unsigned long long) E.d_stride, Ls.d_delta);
        return bad ? FLE_BASALT_E_SELFTEST : FLE_BASALT_OK;
    } catch (const std::exception& e) {
        return fail(msg, msg_len, std::string("check_expert_parity: ") + e.what());
    }
}

// V2: host value of element (r, c) of a Q8_0 matrix [rows][cols] (34 B per 32 values)
float q8_0_value(const std::vector<uint8_t>& w, int cols, int64_t r, int c) {
    const uint8_t* blk = w.data() + ((size_t) r * (cols / 32) + c / 32) * 34;
    uint16_t d;
    std::memcpy(&d, blk, 2);
    __half_raw hr;
    hr.x = d;
    return __half2float(__half(hr)) * (float) (int8_t) blk[2 + c % 32];
}

// V2: the hc8 copy of a Q8_0 matrix must hold the same codes and (per group) the block's scale: q * s == the Q8_0 value, bit for bit
int hc8_q8_0_same(const HcMat& m, const uint8_t* src_dev, const char* what, std::string& log) {
    const int nb = m.cols / 32;
    std::vector<uint8_t> src((size_t) m.rows * nb * 34);
    std::vector<int8_t> q((size_t) m.rows * m.cols);
    std::vector<uint16_t> s((size_t) m.rows * m.srow);
    ck(cudaMemcpy(src.data(), src_dev, src.size(), cudaMemcpyDeviceToHost), what);
    ck(cudaMemcpy(q.data(), m.q, q.size(), cudaMemcpyDeviceToHost), what);
    ck(cudaMemcpy(s.data(), m.s, s.size() * 2, cudaMemcpyDeviceToHost), what);
    size_t bad = 0;
    for (int64_t r = 0; r < m.rows; ++r)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src.data() + ((size_t) r * nb + b) * 34;
            uint16_t d;
            std::memcpy(&d, blk, 2);
            for (int i = 0; i < 32; ++i)
                if (q[(size_t) r * m.cols + b * 32 + i] != (int8_t) blk[2 + i]) ++bad;
            if (m.g == 32) bad += s[(size_t) r * m.srow + b] != d;
            else bad += (s[(size_t) r * m.srow + 2 * b] != d) + (s[(size_t) r * m.srow + 2 * b + 1] != d);
        }
    char line[200];
    std::snprintf(line, sizeof(line), "  hc8 from Q8_0, %-22s [%d x %d, G%d]: %s (%zu differences)\n", what, m.rows, m.cols, m.g, bad ? "DIFFERENT" : "codes and scales taken over", bad);
    log += line;
    std::fputs(line, stdout);
    return bad ? 1 : 0;
}
}  // namespace

FLE_BASALT_EXPORT int fle_basalt_check_mtp(fle_basalt_ctx* ctx, char* msg, size_t msg_len) {
    if (ctx == nullptr || ctx->wm == nullptr || ctx->wm->mtp.il < 0) return FLE_BASALT_E_ARG;
    try {
        ck(cudaSetDevice(ctx->gpu), "cudaSetDevice");
        init_once();
        const Weights& W = *ctx->wm;
        const Layer& L = W.mtp;
        int bad = 0;
        std::string log;
        // 1. hc8 from Q8_0 (only where the source is Q8_0)
        auto src = [&](const char* name) -> const uint8_t* {
            const TensorRef* t = W.find(name);
            return t != nullptr && t->type == kQ8_0 ? (const uint8_t*) t->data : nullptr;
        };
        if (const uint8_t* p = src("blk.40.hc_attn_down_inject.weight")) {
            bad += hc8_q8_0_same(L.attn.down, p, "attn down", log);
            bad += hc8_q8_0_same(L.attn.inject, p + (size_t) LR * (D / 32) * 34, "attn inject", log);
        }
        if (const uint8_t* p = src("blk.40.hc_attn_up.weight")) bad += hc8_q8_0_same(L.attn.up, p, "attn up", log);
        if (const uint8_t* p = src("blk.40.hc_ffn_down_inject.weight")) bad += hc8_q8_0_same(L.ffn.down, p, "ffn down", log);
        if (const uint8_t* p = src("blk.40.hc_ffn_up.weight")) bad += hc8_q8_0_same(L.ffn.up, p, "ffn up", log);
        if (const uint8_t* p = src("blk.40.nextn.hc_head_down.weight")) bad += hc8_q8_0_same(W.nextn.head.down, p, "hc_head down", log);
        if (const uint8_t* p = src("blk.40.nextn.hc_head_up.weight")) bad += hc8_q8_0_same(W.nextn.head.up, p, "hc_head up", log);
        // 2. expert parity blob vs stacked on the draft layer's experts
        char pm[400] = {0};
        const int rp = expert_parity_impl(ctx, L.experts, 40, pm, sizeof(pm));
        std::printf("  %s\n", pm);
        if (rp != FLE_BASALT_OK) ++bad;
        // 3. routed experts against a host reference (expert 3 and 200, one token each): out = W_d (silu(W_g x) * (W_u x)), dequantized Q8_0, float x
        if (L.experts.gu_type == kQ8_0 && L.experts.d_type == kQ8_0) {
            Bufs b;
            cudaStream_t s;
            ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
            std::vector<float> xh(N);
            uint64_t st = 0x51ED270B27ull;
            for (float& v : xh) {
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                v = ((float) ((st >> 40) & 0xffffff) / (float) 0x800000 - 1.0f) * 0.7f;
            }
            float* x = b.alloc<float>(N);
            ck(cudaMemcpy(x, xh.data(), N * 4, cudaMemcpyHostToDevice), "x");
            void* xq = b.alloc<uint8_t>((size_t) (N / 32) * 36);
            K::quantize_q8_1_rows(x, 1, N, xq, s);
            gsync("quantize");
            for (int e : {3, 200}) {
                const std::vector<Entry> es = {{e, {0}}};
                const Plan p = make_plan(es, L.experts.gate, L.experts.g_stride);
                unsigned long long* d_ptr = b.alloc<unsigned long long>(2);
                int32_t* d_start = b.alloc<int32_t>(3);
                int32_t* d_n = b.alloc<int32_t>(4);
                int32_t* d_tok = b.alloc<int32_t>(2);
                int32_t* d_dst = b.alloc<int32_t>(2);
                ck(cudaMemcpy(d_ptr, p.ptr.data(), p.ptr.size() * 8, cudaMemcpyHostToDevice), "ptr");
                ck(cudaMemcpy(d_start, p.start.data(), p.start.size() * 4, cudaMemcpyHostToDevice), "start");
                ck(cudaMemcpy(d_n, &p.ng, 4, cudaMemcpyHostToDevice), "n");
                ck(cudaMemcpy(d_tok, p.tok.data(), p.tok.size() * 4, cudaMemcpyHostToDevice), "tok");
                ck(cudaMemcpy(d_dst, p.dst.data(), p.dst.size() * 4, cudaMemcpyHostToDevice), "dst");
                float* d_out = b.alloc<float>(N);
                void* scratch = b.alloc<uint8_t>(K::native_expert_scratch_bytes(L.experts.L, 1));
                gsync("alloc");
                K::native_expert_grouped(L.experts.L, d_ptr, d_start, d_n, d_dst, d_tok, 1, 1, xq, scratch, d_out, s, 0);
                gsync("native_expert_grouped");
                std::vector<float> out(N);
                ck(cudaMemcpy(out.data(), d_out, N * 4, cudaMemcpyDeviceToHost), "out");
                // host reference
                std::vector<uint8_t> wg(L.experts.g_stride), wu(L.experts.u_stride), wd(L.experts.d_stride);
                ck(cudaMemcpy(wg.data(), L.experts.gate + (size_t) e * L.experts.g_stride, wg.size(), cudaMemcpyDeviceToHost), "wg");
                ck(cudaMemcpy(wu.data(), L.experts.up + (size_t) e * L.experts.u_stride, wu.size(), cudaMemcpyDeviceToHost), "wu");
                ck(cudaMemcpy(wd.data(), L.experts.down + (size_t) e * L.experts.d_stride, wd.size(), cudaMemcpyDeviceToHost), "wd");
                std::vector<double> act(512);
                for (int r = 0; r < 512; ++r) {
                    double g = 0, u = 0;
                    for (int c = 0; c < N; ++c) {
                        g += (double) q8_0_value(wg, N, r, c) * xh[c];
                        u += (double) q8_0_value(wu, N, r, c) * xh[c];
                    }
                    act[r] = g / (1.0 + std::exp(-g)) * u;
                }
                double d2 = 0, r2 = 0;
                for (int r = 0; r < N; ++r) {
                    double o = 0;
                    for (int c = 0; c < 512; ++c) o += (double) q8_0_value(wd, 512, r, c) * act[c];
                    d2 += (out[r] - o) * (out[r] - o);
                    r2 += o * o;
                }
                const double rel = std::sqrt(d2 / std::max(r2, 1e-30));
                char line[200];
                std::snprintf(line, sizeof(line), "  expert %3d (Q8_0, one token) against the host reference: rel. L2 %.3e (q8_1 activations) %s\n", e, rel,
                              rel < 2e-2 ? "ok" : "TOO LARGE");
                log += line;
                std::fputs(line, stdout);
                if (!(rel < 2e-2)) ++bad;
            }
            cudaStreamDestroy(s);
        }
        if (msg && msg_len) std::snprintf(msg, msg_len, "check_mtp: %s (%d failures)", bad ? "FAILED" : "ok", bad);
        return bad ? FLE_BASALT_E_SELFTEST : FLE_BASALT_OK;
    } catch (const std::exception& e) {
        return fail(msg, msg_len, std::string("check_mtp: ") + e.what());
    }
}

FLE_BASALT_EXPORT int fle_basalt_weights_report(fle_basalt_ctx* ctx, char* buf, size_t n) {
    if (ctx == nullptr || (ctx->w == nullptr && ctx->wm == nullptr) || buf == nullptr || n == 0) return FLE_BASALT_E_ARG;
    std::string r = ctx->w != nullptr ? ctx->w->report() : std::string();
    if (ctx->wm != nullptr) r += "MTP draft layer (V2):\n" + ctx->wm->report();
    std::snprintf(buf, n, "%s", r.c_str());
    return FLE_BASALT_OK;
}

FLE_BASALT_EXPORT int fle_basalt_mem_info(int gpu, uint64_t* free_b, uint64_t* total_b) {
    if (free_b == nullptr || total_b == nullptr) return FLE_BASALT_E_ARG;
    int prev = 0;
    cudaGetDevice(&prev);
    size_t f = 0, t = 0;
    const cudaError_t e = (cudaSetDevice(gpu) == cudaSuccess) ? cudaMemGetInfo(&f, &t) : cudaErrorInvalidDevice;
    cudaSetDevice(prev);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return FLE_BASALT_E_CUDA;
    }
    *free_b = f;
    *total_b = t;
    return FLE_BASALT_OK;
}

FLE_BASALT_EXPORT const char* fle_basalt_last_error(void) { return g_msg.c_str(); }

namespace fle_basalt {
// every failure path of the library ends here: clear CUDA's per-thread last error as well, or FLE's next kernel check
// (ggml_cuda_compute_forward reads cudaGetLastError) reports Basalt's failed cudaMalloc as its own error and aborts
void set_last_error(const std::string& s) {
    g_msg = s;
    (void) cudaGetLastError();
}
}  // namespace fle_basalt
