// fle_nvfp4.cu - FLE code (MIT like the rest of FLE), fp4 variant: the routed experts in NVFP4 (see fle_nvfp4.h).
#include "fle_nvfp4.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/pdl.hpp"

namespace fle_basalt {

namespace K = basalt::kernels;

namespace {

int env_int(const char* name, int def) {
    const char* e = std::getenv(name);
    return e != nullptr && *e != 0 ? std::atoi(e) : def;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp4: ") + what + ": " + cudaGetErrorString(e));
}

void aligned16(const void* p, const char* what, int il) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) != 0) throw std::runtime_error(std::string("tensor not 16-byte aligned: ") + what + " (layer " + std::to_string(il) + ")");
}

// FLE_BASALT_NVFP4_REST: which second terms of layer il are used, bit 0 gate and up, bit 1 down
int rest_wanted(int il) {
    static const std::string list = [] {
        const char* e = std::getenv("FLE_BASALT_NVFP4_REST");
        return std::string(e != nullptr ? e : "");
    }();
    if (list.empty() || list == "1") return 3;
    if (list == "0") return 0;
    int want = 0;
    for (size_t at = 0; at < list.size();) {
        size_t end = list.find(',', at);
        if (end == std::string::npos) end = list.size();
        std::string item = list.substr(at, end - at);
        at = end + 1;
        int roles = 3;
        if (item.rfind("d:", 0) == 0) { roles = 2; item.erase(0, 2); }
        else if (item.rfind("gu:", 0) == 0) { roles = 1; item.erase(0, 3); }
        int a = -1, b = -1;
        char tail = 0;
        const int n = std::sscanf(item.c_str(), "%d-%d%c", &a, &b, &tail);
        if (n == 1 && item.find_first_not_of("0123456789") == std::string::npos) b = a;
        else if (n != 2) throw std::runtime_error("FLE_BASALT_NVFP4_REST: cannot read \"" + item + "\" (want layers like 4,7,20-25 or d:0-39,gu:30-39)");
        if (il >= a && il <= b) want |= roles;
    }
    return want;
}

// a small table that lies on the card or in host memory
void copy_table(void* dst, const void* src, size_t bytes, const char* what) {
    cudaPointerAttributes a{};
    const bool dev = cudaPointerGetAttributes(&a, src) == cudaSuccess && a.type == cudaMemoryTypeDevice;
    cudaGetLastError();
    if (dev) ck(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), what);
    else std::memcpy(dst, src, bytes);
}

// ------------------------------------------------------------------------------------------------ FLE_BASALT_MTP_FP4
// The draft layer's experts from Q8_0 into the format of the target's (blocks of 64 values: four UE4M3 scales, 64 E2M1 codes; layout as decode() below reads it), so that a draft step
// runs the tensor-core tiles on 36 instead of 68 bytes per 64 values.  Every matrix gets a scale of its own that puts its largest block scale at 256; a group of 16 values takes the
// scale, out of the eight steps (one octave) down from the one that holds its largest value, with the smallest squared error.
constexpr int kW = kFf * kEmbd, kBl = kW / 64;   // values and blocks a matrix
struct Q8Block { __half d; int8_t q[32]; };
static_assert(sizeof(Q8Block) == 34);

// == ENTWURF-FP4 ANFANG (kernel tests cut this section out and build it alone)
__device__ __forceinline__ float ue4m3(int u) {   // 0 .. 0x7E
    const int e = u >> 3, m = u & 7;
    return e == 0 ? (float) m * 0x1p-9f : (1.0f + (float) m * 0.125f) * __int_as_float((e - 7 + 127) << 23);
}
__device__ __forceinline__ int e2m1(float a, float& w) {   // the code of a magnitude in units of the scale, and its value
    const int c = a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3 : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.0f ? 6 : 7;
    w = c < 5 ? 0.5f * (float) c : c == 5 ? 3.0f : c == 6 ? 4.0f : 6.0f;
    return c;
}
// Largest magnitude of matrix blockIdx.x.  Grid kExperts, 256 threads.
__global__ void fp4_groesst_kernel(const uint8_t* src, float* out) {
    __shared__ float sm[256];
    const int me = threadIdx.x;
    const Q8Block* b = reinterpret_cast<const Q8Block*>(src + (size_t) blockIdx.x * (kW / 32) * 34);
    float m = 0.0f;
    for (int i = me; i < kW / 32; i += 256) {
        int a = 0;
        for (int j = 0; j < 32; ++j) a = max(a, abs((int) b[i].q[j]));
        m = fmaxf(m, (float) a * fabsf(__half2float(b[i].d)));
    }
    sm[me] = m;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (me < o) sm[me] = fmaxf(sm[me], sm[me + o]);
        __syncthreads();
    }
    if (me == 0) out[blockIdx.x] = sm[0];
}
// Blocks of 64 values, one a thread.  Grid (kBl / 1024, kExperts), 1024 threads.  gr [kExperts]: the matrices' scales.  fehl [2]: squared error and squared values (a sample: every 64th block).
__global__ void fp4_runden_kernel(const uint8_t* src, uint8_t* dst, const float* gr, double* fehl) {
    const int bl = blockIdx.x * 1024 + threadIdx.x, e = blockIdx.y;
    const Q8Block* b = reinterpret_cast<const Q8Block*>(src + (size_t) e * (kW / 32) * 34) + 2 * bl;
    const float S = gr[e];
    uint8_t* o = dst + ((size_t) e * kBl + bl) * 36;
    double f2 = 0.0, v2 = 0.0;
    for (int s = 0; s < 4; ++s) {
        const Q8Block& q = b[s >> 1];
        const float d = __half2float(q.d) / S;
        float v[16], g = 0.0f;
        for (int j = 0; j < 16; ++j) {
            v[j] = (float) q.q[16 * (s & 1) + j] * d;
            g = fmaxf(g, fabsf(v[j]));
        }
        int u0 = 1;
        while (u0 < 0x7E && ue4m3(u0) * 6.0f < g) ++u0;
        int best = u0;
        float fb = 3.0e38f;
        for (int u = u0; u >= max(1, u0 - 7); --u) {
            const float t = ue4m3(u), r = 1.0f / t;
            float f = 0.0f;
            for (int j = 0; j < 16; ++j) {
                float w;
                e2m1(fabsf(v[j]) * r, w);
                const float x = fabsf(v[j]) - w * t;
                f += x * x;
            }
            if (f < fb) { fb = f; best = u; }
        }
        const float r = 1.0f / ue4m3(best);
        int c[16];
        for (int j = 0; j < 16; ++j) {
            float w;
            c[j] = e2m1(fabsf(v[j]) * r, w) | (v[j] < 0.0f ? 8 : 0);
            v2 += (double) (v[j] * S) * (double) (v[j] * S);
        }
        f2 += (double) fb * (double) S * (double) S;
        o[s] = (uint8_t) best;
        for (int j = 0; j < 8; ++j) o[4 + 8 * s + j] = (uint8_t) (c[j] | c[j + 8] << 4);
    }
    if (bl % 64 == 0) {
        atomicAdd(fehl, f2);
        atomicAdd(fehl + 1, v2);
    }
}
// == ENTWURF-FP4 ENDE

bool g_ziel_nvfp4 = false;   // a layer of the main model has NVFP4 experts: the window's scratch rows are sized for them

}  // namespace

// The second weight terms: blk.N.ffn_{gate,up,down}_exps.rest2 (I8, two bits a weight) in place, and their table expert -> slot (blk.N.ffn_exps.rest_slot,
// I32 [256, 2]: gate and up, then down; missing: every expert has one, slot = expert id)
void Weights::build_rest_nvfp4(int il, Experts& E) {
    static const char* const part[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    const std::string pre = "blk." + std::to_string(il) + ".", at = " (layer " + std::to_string(il) + ")";
    static int n_gu = 0, n_d = 0, n_layers = 0, n_off = 0;
    const int want = rest_wanted(il);
    K::rest::Rest R;
    bool there = false;
    for (int m = 0; m < 3; ++m) {
        static bool said = false;
        if (find(pre + part[m] + ".rest") != nullptr && !said) {
            said = true;
            std::fprintf(stderr, "fle-basalt nvfp4: second weight terms in NVFP4 (.rest) are not read, only the two-bit form (.rest2): the first terms alone from layer %d on\n", il);
        }
        const std::string name = pre + part[m] + ".rest2";
        const TensorRef* t = find(name);
        if (t == nullptr) continue;
        there = true;
        const int64_t cols = m == 2 ? kFf : kEmbd, rows = m == 2 ? kEmbd : kFf, n = t->ne[2];
        if (n < 1 || n > kExperts) throw std::runtime_error("unexpected number of slots: " + name);
        const TensorRef& r = tensor(name, 24 /* GGML_TYPE_I8 */, {cols / 4, rows, n});   // refuses a tensor outside this GPU's memory
        if (r.nbytes != (uint64_t) (cols / 4 * rows * n)) throw std::runtime_error("unexpected size: " + name);
        aligned16(r.data, "rest2", il);
        int& have = R.n_slot[m == 2 ? 1 : 0];
        if (have != 0 && have != (int) n) throw std::runtime_error("gate and up have different numbers of second terms" + at);
        have = (int) n;
        if (want & (m == 2 ? 2 : 1)) R.data[m] = (const uint8_t*) r.data;
    }
    if (there) {
        std::vector<int32_t> slot((size_t) 2 * kExperts, -1);
        const std::string name = pre + "ffn_exps.rest_slot";
        if (const TensorRef* t = find(name)) {
            if (t->type != 26 /* GGML_TYPE_I32 */ || t->ne[0] != kExperts || t->ne[1] != 2 || t->ne[2] != 1 || t->nbytes != (uint64_t) 2 * kExperts * 4)
                throw std::runtime_error("unexpected type/shape: " + name + " (want I32 [256, 2])");
            copy_table(slot.data(), t->data, slot.size() * 4, name.c_str());
        } else {
            for (int k = 0; k < 2; ++k) {
                if (R.n_slot[k] != 0 && R.n_slot[k] != kExperts) throw std::runtime_error("second weight terms for some experts only, but no table " + name);
                for (int e = 0; e < kExperts && R.n_slot[k] != 0; ++e) slot[(size_t) (k * kExperts + e)] = e;
            }
        }
        for (int k = 0; k < 2; ++k) {
            std::vector<char> used((size_t) std::max(1, R.n_slot[k]), 0);
            int n = 0;
            for (int e = 0; e < kExperts; ++e) {
                const int s = slot[(size_t) (k * kExperts + e)];
                if (s < 0) continue;
                if (s >= R.n_slot[k] || used[(size_t) s]) throw std::runtime_error("bad slot of expert " + std::to_string(e) + ": " + name);
                used[(size_t) s] = 1;
                ++n;
            }
            if (want >> k & 1) (k == 0 ? n_gu : n_d) += n;
            else n_off += n;
        }
        if (R.data[0] != nullptr || R.data[1] != nullptr || R.data[2] != nullptr) {
            int32_t* d = (int32_t*) dalloc(slot.size() * 4, kMemExpertTables, "rest slots");
            ck(cudaMemcpy(d, slot.data(), slot.size() * 4, cudaMemcpyHostToDevice), "rest slots");
            R.slot = d;
            ++n_layers;
        }
    }
    E.rest = R;
    if (il == kLayers - 1 && (n_layers != 0 || n_off != 0))
        std::fprintf(stderr, "fle-basalt nvfp4: second weight terms in %d layers: gate and up of %d experts, down of %d (FLE_BASALT_NVFP4_REST; %d of the file's left out)%s\n",
                     n_layers, n_gu, n_d, n_off, nvfp4_tiles(E) ? "" : "; NOT used by the int8 kernels");
}

// The layer's experts when they are NVFP4 (false: another type, the caller goes on with the K-quant ways).  FLE's stacked tensors in place, no copy;
// an expert has no 16-byte tail there, its matrix scales are F32 tensors of their own, on the card or on the host.
bool Weights::build_experts_nvfp4(int il, Experts& E) {
    const std::string pre = "blk." + std::to_string(il) + ".";
    static const char* const part[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    int n40 = 0, n_found = 0;
    for (const char* p : part) {
        const TensorRef* t = find(pre + p + ".weight");
        n_found += t != nullptr;
        n40 += t != nullptr && t->type == kNVFP4;
    }
    // FLE_BASALT_MTP_FP4=1 (default 0): the draft layer's Q8_0 experts are rounded to NVFP4 here, on the card
    TensorRef um[3];
    std::vector<float> um_s[3];
    const bool entwurf = il >= kLayers;
    bool umgerechnet = false;
    if (n40 == 0 && entwurf && n_found == 3 && env_int("FLE_BASALT_MTP_FP4", 0) != 0) {
        const char* warum = nullptr;
        for (int m = 0; m < 3; ++m) {
            um[m] = tensor(pre + part[m] + ".weight", -1, m < 2 ? std::initializer_list<int64_t>{kEmbd, kFf, kExperts} : std::initializer_list<int64_t>{kFf, kEmbd, kExperts});
            if (um[m].type != kQ8_0 || um[m].nbytes != (uint64_t) kExperts * (kW / 32) * 34) warum = "they are not Q8_0";
        }
        const size_t je = (size_t) kExperts * kBl * 36, rest = (size_t) std::max(0, env_int("FLE_BASALT_MTP_FP4_FREI", 900)) << 20;
        size_t frei = 0, ges = 0;
        cudaMemGetInfo(&frei, &ges);
        if (warum == nullptr && !g_ziel_nvfp4) warum = "the main model's experts are not NVFP4";
        if (warum == nullptr && frei < 3 * je + rest) warum = "less than FLE_BASALT_MTP_FP4_FREI (900 MiB) would stay free on the card";
        if (warum != nullptr) {
            std::fprintf(stderr, "fle-basalt nvfp4: FLE_BASALT_MTP_FP4: the draft layer's experts stay as they are: %s\n", warum);
            return false;
        }
        float* gr = nullptr;
        double* fehl = nullptr;
        ck(cudaMalloc((void**) &gr, (size_t) kExperts * 4), "draft scales");
        ck(cudaMalloc((void**) &fehl, 16), "draft error");
        ck(cudaMemset(fehl, 0, 16), "draft error");
        for (int m = 0; m < 3; ++m) {   // all on the default stream; the memcpys below wait for it
            uint8_t* ziel = (uint8_t*) dalloc(je, kMemMtp, "draft experts in NVFP4");
            fp4_groesst_kernel<<<kExperts, 256>>>((const uint8_t*) um[m].data, gr);
            um_s[m].resize(kExperts);
            ck(cudaMemcpy(um_s[m].data(), gr, (size_t) kExperts * 4, cudaMemcpyDeviceToHost), "draft scales");
            for (float& s : um_s[m]) s = s > 0.0f && std::isfinite(s) ? s / (6.0f * 256.0f) : 1.0f;
            ck(cudaMemcpy(gr, um_s[m].data(), (size_t) kExperts * 4, cudaMemcpyHostToDevice), "draft scales");
            fp4_runden_kernel<<<dim3(kBl / 1024, kExperts), 1024>>>((const uint8_t*) um[m].data, ziel, gr, fehl);
            um[m].data = ziel;
            um[m].type = kNVFP4;
            um[m].nbytes = je;
        }
        double fh[2] = {0, 0};
        ck(cudaMemcpy(fh, fehl, 16, cudaMemcpyDeviceToHost), "draft error");
        ck(cudaDeviceSynchronize(), "draft experts");   // the library's non-blocking streams do not wait for the default stream
        cudaFree(gr);
        cudaFree(fehl);
        umgerechnet = true;
        n40 = 3;
        std::fprintf(stderr, "fle-basalt nvfp4: draft layer: experts rounded from Q8_0 to NVFP4 (FLE_BASALT_MTP_FP4=1), %.1f MiB, relative error %.4f\n", 3.0 * je / 1048576.0,
                     fh[1] > 0 ? std::sqrt(fh[0] / fh[1]) : 0.0);
    }
    if (n40 == 0) return false;
    const std::string at = " (layer " + std::to_string(il) + ")";
    if (n40 != 3 || n_found != 3) throw std::runtime_error("NVFP4 experts need gate, up and down in NVFP4, all on the card" + at);
    if (find("fle.moecache.blk." + std::to_string(il) + ".gate") != nullptr)
        throw std::runtime_error("NVFP4 experts from FLE's MoE cache or host memory are not supported: this variant needs every expert on the card" + at);
    if (entwurf && !g_ziel_nvfp4) throw std::runtime_error("NVFP4 experts in the MTP draft layer need a main model with NVFP4 experts" + at);
    const TensorRef& tg = umgerechnet ? um[0] : tensor(pre + "ffn_gate_exps.weight", kNVFP4, {kEmbd, kFf, kExperts});   // refuses a tensor outside this GPU's memory
    const TensorRef& tu = umgerechnet ? um[1] : tensor(pre + "ffn_up_exps.weight", kNVFP4, {kEmbd, kFf, kExperts});
    const TensorRef& td = umgerechnet ? um[2] : tensor(pre + "ffn_down_exps.weight", kNVFP4, {kFf, kEmbd, kExperts});
    if (!K::native_expert_supported(kNVFP4, kNVFP4, kEmbd, kFf, -1)) throw std::runtime_error("native_expert_supported says no to NVFP4" + at);
    K::NativeExpertLayout L = K::native_expert_layout(kNVFP4, kNVFP4, kEmbd, kFf, 0.0f, -1);
    L.bytes -= 16;   // Basalt's blob ends in the FP32 scales; FLE's tensors do not (nv_scale below)
    const uint64_t bg = tg.nbytes / kExperts, bu = tu.nbytes / kExperts, bd = td.nbytes / kExperts;
    if (bg != L.up_off || bu != L.down_off - L.up_off || bd != L.bytes - L.down_off || bg != bu || bg != bd || bg != (uint64_t) kFf * kEmbd / 64 * 36)
        throw std::runtime_error("NVFP4 expert strides are not " + std::to_string((uint64_t) kFf * kEmbd / 64 * 36) + " bytes: gate " + std::to_string(bg) + ", up " +
                                 std::to_string(bu) + ", down " + std::to_string(bd) + at);
    aligned16(tg.data, "ffn_gate_exps", il);
    aligned16(tu.data, "ffn_up_exps", il);
    aligned16(td.data, "ffn_down_exps", il);
    E.gu_type = E.up_type = E.d_type = kNVFP4;
    E.gate = (const uint8_t*) tg.data;
    E.up = (const uint8_t*) tu.data;
    E.down = (const uint8_t*) td.data;
    E.g_stride = bg;
    E.u_stride = bu;
    E.d_stride = bd;
    // the scale table [expert][4]: gate, up, down, 0
    std::vector<float> tab((size_t) kExperts * 4, 0.0f);
    int n_scale = 0;
    bool unit = true;
    for (int m = 0; m < 3; ++m) {
        std::vector<float> s(kExperts, 1.0f);
        const std::string name = pre + part[m] + ".scale";
        if (umgerechnet) {
            s = um_s[m];
            ++n_scale;
        } else if (const TensorRef* t = find(name)) {
            if (t->type != kF32 || t->ne[0] != kExperts || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1 || t->nbytes != (uint64_t) kExperts * 4)
                throw std::runtime_error("unexpected type/shape: " + name + " (want F32 [256])");
            cudaPointerAttributes a{};
            const bool dev = cudaPointerGetAttributes(&a, t->data) == cudaSuccess && a.type == cudaMemoryTypeDevice;
            cudaGetLastError();
            if (dev) ck(cudaMemcpy(s.data(), t->data, (size_t) kExperts * 4, cudaMemcpyDeviceToHost), name.c_str());
            else std::memcpy(s.data(), t->data, (size_t) kExperts * 4);
            ++n_scale;
        }
        for (int e = 0; e < kExperts; ++e) {
            if (!std::isfinite(s[(size_t) e])) throw std::runtime_error("scale of expert " + std::to_string(e) + " is not finite: " + name);
            unit = unit && s[(size_t) e] == 1.0f;
            tab[(size_t) e * 4 + m] = s[(size_t) e];
        }
    }
    float* d_tab = (float*) dalloc((size_t) kExperts * 16, kMemExpertTables, "nvfp4 scales");
    ck(cudaMemcpy(d_tab, tab.data(), (size_t) kExperts * 16, cudaMemcpyHostToDevice), "nvfp4 scales");
    // the stacked layout: offsets are distances from the gate tensor (modulo 2^64 when the other tensor lies below)
    L.up_off = (size_t) ((uintptr_t) E.up - (uintptr_t) E.gate);
    L.down_off = (size_t) ((uintptr_t) E.down - (uintptr_t) E.gate);
    L.g_base = (uint64_t) (uintptr_t) E.gate;
    L.g_stride = bg;
    L.d_delta = 0;   // gate and down have the same bytes per expert
    L.nv_scale = d_tab;
    E.L = L;
    E.nvfp4 = true;
    E.nv_scale = d_tab;
    E.nv_unit = unit;
    build_rest_nvfp4(il, E);
    static_assert((uint64_t) kFf * kEmbd / 64 * 36 * kExperts < (1ull << 32), "the kernels take the expert id from a 32-bit offset (nvfp4_expert_scales)");
    std::vector<int32_t> res(kExperts);
    std::vector<unsigned long long> off(kExperts);
    static const bool takt = env_int("FLE_BASALT_TAKT_EXPERTEN", 0) != 0;
    if (takt && il == 0) std::fprintf(stderr, "fle-basalt: FLE_BASALT_TAKT_EXPERTEN=1: TIMING ONLY, every expert of a decode window is read from expert 0, the text is WRONG\n");
    for (int e = 0; e < kExperts; ++e) {
        res[(size_t) e] = e;
        off[(size_t) e] = takt ? 0ull : (unsigned long long) e * bg;
    }
    E.res = (int32_t*) dalloc((size_t) kExperts * 4, kMemExpertTables, "res");
    E.slot_off = (unsigned long long*) dalloc((size_t) kExperts * 8, kMemExpertTables, "slot_off");
    ck(cudaMemcpy(E.res, res.data(), (size_t) kExperts * 4, cudaMemcpyHostToDevice), "res");
    ck(cudaMemcpy(E.slot_off, off.data(), (size_t) kExperts * 8, cudaMemcpyHostToDevice), "slot_off");
    if (!entwurf) g_ziel_nvfp4 = true;
    if (n_scale != 0 && n_scale != 3)
        std::fprintf(stderr, "fle-basalt nvfp4: layer %d has %d of its 3 expert scale tensors, the missing ones count as 1\n", il, n_scale);
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "fle-basalt nvfp4: experts in NVFP4 from layer %d on, %d of 3 scale tensors there%s; decode on %s\n", il, n_scale, unit ? " (all scales 1)" : "",
                     nvfp4_tiles(E) ? "the tensor-core tiles (FLE_BASALT_NVFP4_TILES=0: the int8 kernels)" : "the int8 kernels (FLE_BASALT_NVFP4_TILES=0)");
    }
    return true;
}

bool nvfp4_tiles(const Experts& E) {
    static const bool on = env_int("FLE_BASALT_NVFP4_TILES", 1) != 0;
    return on && E.nvfp4 && !E.stage;
}

void nvfp4_window(const Layer& L, const unsigned long long* ptr, const int32_t* start, const int32_t* n_groups, const int32_t* dst, const int32_t* tok,
                  int T, const float* x, void* xh, void* h, float* parts, bool pdl, void* stream) {
    static const int form = std::max(0, std::min(2, env_int("FLE_BASALT_NVFP4_FORM", 0)));
    static const int pdl_mode = env_int("FLE_BASALT_NVFP4_PDL", 1);
    K::moe::Experts ex;
    ex.n_expert = kExperts;
    ex.hidden = kEmbd;
    ex.ff = kFf;
    ex.type = kNVFP4;
    ex.layout = &L.experts.L;
    ex.rest = L.experts.rest.any() ? &L.experts.rest : nullptr;
    K::moe::TilePlan p;
    p.ptr = ptr;
    p.start = start;
    p.n_groups = n_groups;
    p.dst = dst;
    p.tok = tok;
    p.pairs = T * 8;
    // as Basalt's verify window: the first launch waits for the router's plan, the tile kernels chain by programmatic dependent launch
    K::PdlScope ps(pdl && pdl_mode != 0, pdl_mode != 2);
    K::moe::gate_up_tile(ex, p, x, T, (uint16_t*) xh, (uint16_t*) h, stream, form);
    K::moe::down_tile(ex, p, (const uint16_t*) h, parts, stream, form);
}

// ------------------------------------------------------------------------------------------------ FLE_BASALT_NVFP4_CHECK
namespace {

// rows x cols NVFP4 values as double (value = E2M1 code x UE4M3 scale; the matrix scale is applied to the products); f: the same values' fields of the
// second weight term, or empty (field 2 everywhere: the first term alone)
void decode(const std::vector<uint8_t>& b, const std::vector<uint32_t>& f, std::vector<double>& v) {
    const size_t nb = b.size() / 36;
    v.resize(nb * 64);
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* p = b.data() + i * 36;
        for (int s = 0; s < 4; ++s) {
            const int u = p[s] & 0x7F, e = u >> 3, m = u & 7;
            const double d = u == 0x7F ? 0.0 : e == 0 ? m / 512.0 : std::ldexp(1.0 + m / 8.0, e - 7);
            const uint32_t w = f.empty() ? K::rest::kNeutral : f[i * 4 + (size_t) s];
            for (int j = 0; j < 16; ++j) {
                const unsigned c = p[4 + 8 * s + (j & 7)] >> (j < 8 ? 0 : 4) & 15u;
                v[i * 64 + (size_t) (16 * s + j)] = K::rest::e2m3_value(c, K::rest::field_of(w, j)) * d;
            }
        }
    }
}

double f16r(double v) { return (double) K::f32_from_f16(K::f16_from_f32((float) v)); }

}  // namespace

void nvfp4_check(const Layer& L, const unsigned long long* ptr, const int32_t* start, const int32_t* n_groups, const int32_t* dst, const int32_t* tok, int T,
                 const float* x, const float* parts, void* stream) {
    static const int n_check = env_int("FLE_BASALT_NVFP4_CHECK", 0);
    if (n_check <= 0) return;
    static std::map<int, int> calls;
    int& n = calls[L.il];
    if (n >= n_check) return;
    cudaStream_t cs = (cudaStream_t) stream;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &st) != cudaSuccess || st != cudaStreamCaptureStatusNone) {
        cudaGetLastError();
        return;   // a window being captured runs nothing now
    }
    ++n;
    ck(cudaStreamSynchronize(cs), "check: wait");
    const Experts& E = L.experts;
    const int pairs = T * 8;
    int32_t ng = 0;
    ck(cudaMemcpy(&ng, n_groups, 4, cudaMemcpyDeviceToHost), "check: groups");
    if (ng <= 0 || ng > pairs) {
        std::fprintf(stderr, "fle-basalt nvfp4 check: layer %d, T %d: %d groups in the plan\n", L.il, T, ng);
        return;
    }
    std::vector<unsigned long long> hp((size_t) ng);
    std::vector<int32_t> hs((size_t) ng + 1), hd((size_t) pairs), ht((size_t) pairs);
    std::vector<float> hx((size_t) T * kEmbd), tab((size_t) kExperts * 4), y((size_t) kEmbd);
    ck(cudaMemcpy(hp.data(), ptr, hp.size() * 8, cudaMemcpyDeviceToHost), "check: ptr");
    ck(cudaMemcpy(hs.data(), start, hs.size() * 4, cudaMemcpyDeviceToHost), "check: start");
    ck(cudaMemcpy(hd.data(), dst, hd.size() * 4, cudaMemcpyDeviceToHost), "check: dst");
    ck(cudaMemcpy(ht.data(), tok, ht.size() * 4, cudaMemcpyDeviceToHost), "check: tok");
    ck(cudaMemcpy(hx.data(), x, hx.size() * 4, cudaMemcpyDeviceToHost), "check: x");
    ck(cudaMemcpy(tab.data(), E.nv_scale, tab.size() * 4, cudaMemcpyDeviceToHost), "check: scales");
    // the second weight terms, when the tiles compute with them
    const K::rest::Rest& R = E.rest;
    std::vector<int32_t> slots((size_t) 2 * kExperts, -1);
    if (R.any() && nvfp4_tiles(E)) ck(cudaMemcpy(slots.data(), R.slot, slots.size() * 4, cudaMemcpyDeviceToHost), "check: slots");
    const auto fields = [&](int m, int ex) {   // expert ex's field words of role m (empty: none)
        std::vector<uint32_t> f;
        const int s = slots[(size_t) ((m == 2 ? K::rest::kSlotDown : 0) + ex)];
        if (s < 0 || R.data[m] == nullptr) return f;
        f.resize((size_t) kFf * kEmbd / 16);
        ck(cudaMemcpy(f.data(), R.data[m] + (size_t) s * f.size() * 4, f.size() * 4, cudaMemcpyDeviceToHost), "check: second terms");
        return f;
    };
    // the first group's first entry, a middle group's last and the last group's last
    const int gs[3] = {0, ng / 2, ng - 1};
    for (int i = 0; i < 3; ++i) {
        const int g = gs[i];
        if (i > 0 && g == gs[i - 1]) continue;
        const int e = i == 0 ? hs[(size_t) g] : hs[(size_t) g + 1] - 1;
        const uint64_t off = hp[(size_t) g] - (uint64_t) (uintptr_t) E.gate;
        const int ex = (int) (off / E.g_stride);
        if (e < 0 || e >= pairs || off % E.g_stride != 0 || ex < 0 || ex >= kExperts || ht[(size_t) e] < 0 || ht[(size_t) e] >= T || hd[(size_t) e] < 0 || hd[(size_t) e] >= pairs) {
            std::fprintf(stderr, "fle-basalt nvfp4 check: layer %d, T %d, group %d: bad plan entry\n", L.il, T, g);
            continue;
        }
        std::vector<uint8_t> b((size_t) E.g_stride);
        std::vector<double> wg, wu, wd;
        ck(cudaMemcpy(b.data(), E.gate + (size_t) ex * E.g_stride, b.size(), cudaMemcpyDeviceToHost), "check: gate");
        const std::vector<uint32_t> fg = fields(0, ex), fu = fields(1, ex), fd = fields(2, ex);
        decode(b, fg, wg);
        ck(cudaMemcpy(b.data(), E.up + (size_t) ex * E.u_stride, b.size(), cudaMemcpyDeviceToHost), "check: up");
        decode(b, fu, wu);
        ck(cudaMemcpy(b.data(), E.down + (size_t) ex * E.d_stride, b.size(), cudaMemcpyDeviceToHost), "check: down");
        decode(b, fd, wd);
        const double sg = tab[(size_t) ex * 4], su = tab[(size_t) ex * 4 + 1], sd = tab[(size_t) ex * 4 + 2];
        const float* xr = hx.data() + (size_t) ht[(size_t) e] * kEmbd;
        std::vector<double> xv(kEmbd), hv(kFf);
        for (int k = 0; k < kEmbd; ++k) xv[(size_t) k] = f16r(xr[k]);
        for (int r = 0; r < kFf; ++r) {
            double a = 0, u = 0;
            for (int k = 0; k < kEmbd; ++k) {
                a += wg[(size_t) r * kEmbd + k] * xv[(size_t) k];
                u += wu[(size_t) r * kEmbd + k] * xv[(size_t) k];
            }
            a *= sg;
            u *= su;
            hv[(size_t) r] = f16r(a / (1.0 + std::exp(-a)) * u);
        }
        ck(cudaMemcpy(y.data(), parts + (size_t) hd[(size_t) e] * kEmbd, y.size() * 4, cudaMemcpyDeviceToHost), "check: parts");
        double err = 0, ref = 0;
        for (int c = 0; c < kEmbd; ++c) {
            double s = 0;
            for (int k = 0; k < kFf; ++k) s += wd[(size_t) c * kFf + k] * hv[(size_t) k];
            s *= sd;
            err += (s - y[(size_t) c]) * (s - y[(size_t) c]);
            ref += s * s;
        }
        std::fprintf(stderr, "fle-basalt nvfp4 check: layer %d, T %d, %s, expert %d (second terms: gate/up %s, down %s), row %d, pair %d, scales %.4g %.4g %.4g: rel RMS %.3e (|ref| %.3e)\n", L.il, T,
                     nvfp4_tiles(E) ? "tiles" : "int8 kernels", ex, fg.empty() && fu.empty() ? "no" : "yes", fd.empty() ? "no" : "yes", ht[(size_t) e], hd[(size_t) e], sg, su, sd, ref > 0 ? std::sqrt(err / ref) : std::sqrt(err),
                     std::sqrt(ref / kEmbd));
    }
}

}  // namespace fle_basalt
