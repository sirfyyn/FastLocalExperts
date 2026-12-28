// fle_dense_fp4.cu - FLE code (MIT like the rest of FLE): NVFP4 rows of the layers' dense projections (see fle_dense_fp4.h; the form: basalt/kernels/fle_fp4_rows.hpp).
#include "fle_dense_fp4.h"

#include "fle_nvfp4.h"
#include "fle_weights.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "basalt/kernels/fle_fp4_rows.hpp"

namespace fle_basalt {

namespace K = basalt::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("FLE_BASALT_DENSE_FP4: ") + what + ": " + cudaGetErrorString(e));
}

const char* wert() {
    const char* e = std::getenv("FLE_BASALT_DENSE_FP4");
    return e != nullptr && *e != 0 && std::strcmp(e, "0") != 0 ? e : nullptr;
}

// ------------------------------------------------------------------------------------------------ kernels, one thread per 256 values of a row
struct Q8Block { __half d; int8_t q[32]; };
static_assert(sizeof(Q8Block) == 34);

__device__ __forceinline__ float ue4m3(int u) {   // 0 .. 0x7E
    const int e = u >> 3, m = u & 7;
    return e == 0 ? (float) m * 0x1p-9f : (1.0f + (float) m * 0.125f) * __int_as_float((e - 7 + 127) << 23);
}
__device__ __forceinline__ float e2m1_wert(int c) {   // 0 .. 15
    const int a = c & 7;
    const float w = a < 5 ? 0.5f * (float) a : a == 5 ? 3.0f : a == 6 ? 4.0f : 6.0f;
    return c & 8 ? -w : w;
}
__device__ __forceinline__ int e2m1(float a, float& w) {   // the code of a magnitude in units of the scale, and its value
    const int c = a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3 : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.0f ? 6 : 7;
    w = e2m1_wert(c);
    return c;
}

// ggml's NVFP4 blocks (four of 36 bytes: 4 scales, then per group of 16 its values v low and v + 8 high in byte v) -> the row form.  sb super-blocks in all.
__global__ void __launch_bounds__(256) fp4_packen_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int sb) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= sb) return;
    const uint8_t* a = src + (size_t) i * 144;
    uint8_t* o = dst + (size_t) i * K::kFp4RowSb;
    for (int g = 0; g < 16; ++g) o[g] = a[36 * (g >> 2) + (g & 3)] & 0x7f;
    for (int j = 0; j < 8; ++j) {
        const uint8_t* lo = a + 36 * (j >> 1) + 4 + 16 * (j & 1);   // group 2 j; group 2 j + 1 follows
        for (int v = 0; v < 16; ++v) {
            const int s = v < 8 ? 0 : 4;
            o[16 + 16 * j + v] = (uint8_t) (((lo[v & 7] >> s) & 15) | ((lo[8 + (v & 7)] >> s) & 15) << 4);
        }
    }
}

// the largest magnitude of a Q8_0 matrix
__global__ void __launch_bounds__(256) fp4_groesst_kernel(const Q8Block* __restrict__ b, int n, float* out) {
    __shared__ float sm[256];
    const int me = threadIdx.x;
    float m = 0.0f;
    for (int i = blockIdx.x * 256 + me; i < n; i += gridDim.x * 256) {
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
    if (me == 0) atomicMax(reinterpret_cast<int*>(out), __float_as_int(sm[0]));   // magnitudes: their bits are in order
}

// Q8_0 rows -> the row form: every group of 16 takes the scale, out of the eight steps (one octave) down from the one that holds its largest value, with the smallest squared error
__global__ void __launch_bounds__(256) fp4_runden_kernel(const Q8Block* __restrict__ src, uint8_t* __restrict__ dst, int sb, float S) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= sb) return;
    const Q8Block* b = src + (size_t) i * 8;
    uint8_t* o = dst + (size_t) i * K::kFp4RowSb;
    for (int g = 0; g < 16; ++g) {
        const Q8Block& q = b[g >> 1];
        const float d = __half2float(q.d) / S;
        float v[16], gr = 0.0f;
        for (int j = 0; j < 16; ++j) {
            v[j] = (float) q.q[16 * (g & 1) + j] * d;
            gr = fmaxf(gr, fabsf(v[j]));
        }
        int u0 = 1;
        while (u0 < 0x7E && ue4m3(u0) * 6.0f < gr) ++u0;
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
        o[g] = (uint8_t) best;
        for (int j = 0; j < 16; ++j) {
            float w;
            const int c = e2m1(fabsf(v[j]) * r, w) | (v[j] < 0.0f ? 8 : 0);
            uint8_t& z = o[16 + 16 * (g >> 1) + j];
            z = g & 1 ? (uint8_t) ((z & 0x0f) | c << 4) : (uint8_t) c;
        }
    }
}

// squared difference between the row form (times S) and the Q8_0 rows, and the squared rows: sum [2]
__global__ void __launch_bounds__(256) fp4_abstand_kernel(const Q8Block* __restrict__ src, const uint8_t* __restrict__ w, int sb, float S, double* sum) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    double f = 0.0, q2 = 0.0;
    if (i < sb) {
        const Q8Block* b = src + (size_t) i * 8;
        const uint8_t* o = w + (size_t) i * K::kFp4RowSb;
        for (int g = 0; g < 16; ++g) {
            const Q8Block& q = b[g >> 1];
            const float d = __half2float(q.d), s = ue4m3(o[g] & 0x7f) * S;
            for (int j = 0; j < 16; ++j) {
                const float a = (float) q.q[16 * (g & 1) + j] * d, z = e2m1_wert(o[16 + 16 * (g >> 1) + j] >> (g & 1 ? 4 : 0) & 15) * s;
                f += (double) (a - z) * (double) (a - z);
                q2 += (double) a * (double) a;
            }
        }
    }
    for (int k = 0; k < 2; ++k) {
        double v = k == 0 ? f : q2;
        for (int o2 = 16; o2 > 0; o2 >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o2);
        if ((threadIdx.x & 31) == 0) atomicAdd(sum + k, v);
    }
}

// ------------------------------------------------------------------------------------------------ a GGUF file's tensor table (no library, the file format as documented in ggml/docs/gguf.md)
struct Gguf {
    struct T { int type = -1; std::vector<uint64_t> ne; uint64_t off = 0; };
    std::string pfad;
    std::ifstream f;
    std::map<std::string, T> t;
    uint64_t daten = 0;

    template <typename V> V les() {
        V v{};
        f.read(reinterpret_cast<char*>(&v), sizeof v);
        if (!f) throw std::runtime_error("FLE_BASALT_DENSE_FP4: " + pfad + " ends in its header");
        return v;
    }
    std::string text() {
        const uint64_t n = les<uint64_t>();
        if (n > (1u << 20)) throw std::runtime_error("FLE_BASALT_DENSE_FP4: " + pfad + ": a string of " + std::to_string(n) + " bytes in the header");
        std::string s((size_t) n, 0);
        f.read(s.data(), (std::streamsize) n);
        return s;
    }
    static int breite(uint32_t ty) {   // bytes of a scalar metadata type, 0: string or array
        switch (ty) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    }
    void weiter(uint32_t ty) {
        if (const int b = breite(ty)) { f.seekg(b, std::ios::cur); return; }
        if (ty == 8) { f.seekg((std::streamoff) les<uint64_t>(), std::ios::cur); return; }
        if (ty != 9) throw std::runtime_error("FLE_BASALT_DENSE_FP4: " + pfad + ": metadata type " + std::to_string(ty));
        const uint32_t et = les<uint32_t>();
        const uint64_t n = les<uint64_t>();
        if (const int b = breite(et)) f.seekg((std::streamoff) (n * b), std::ios::cur);
        else for (uint64_t i = 0; i < n; ++i) weiter(et);
    }
    explicit Gguf(const std::string& p) : pfad(p), f(p, std::ios::binary) {
        if (!f) throw std::runtime_error("FLE_BASALT_DENSE_FP4: cannot open " + p + " (0, 1 or the path of a GGUF file)");
        if (les<uint32_t>() != 0x46554747u) throw std::runtime_error("FLE_BASALT_DENSE_FP4: not a GGUF file: " + p);
        const uint32_t ver = les<uint32_t>();
        if (ver < 2 || ver > 3) throw std::runtime_error("FLE_BASALT_DENSE_FP4: GGUF version " + std::to_string(ver) + ": " + p);
        const uint64_t nt = les<uint64_t>(), nk = les<uint64_t>();
        uint64_t al = 32;
        for (uint64_t i = 0; i < nk; ++i) {
            const std::string k = text();
            const uint32_t ty = les<uint32_t>();
            if (k == "general.alignment" && ty == 4) al = les<uint32_t>();
            else weiter(ty);
        }
        for (uint64_t i = 0; i < nt; ++i) {
            const std::string k = text();
            T x;
            const uint32_t nd = les<uint32_t>();
            if (nd > 8) throw std::runtime_error("FLE_BASALT_DENSE_FP4: " + p + ": tensor with " + std::to_string(nd) + " dimensions");
            for (uint32_t d = 0; d < nd; ++d) x.ne.push_back(les<uint64_t>());
            x.type = (int) les<uint32_t>();
            x.off = les<uint64_t>();
            t[k] = x;
        }
        const uint64_t e = (uint64_t) f.tellg();
        daten = (e + al - 1) / al * al;
    }
    // dst == nullptr: only whether the file has the tensor, with this type and shape and all of its bytes
    void lies(const std::string& name, int type, std::initializer_list<uint64_t> ne, void* dst, size_t bytes) {
        const auto it = t.find(name);
        if (it == t.end()) throw std::runtime_error("FLE_BASALT_DENSE_FP4: " + pfad + " has no tensor " + name);
        std::vector<uint64_t> a = it->second.ne, b(ne);
        while (a.size() > 1 && a.back() == 1) a.pop_back();
        if (it->second.type != type || a != b) throw std::runtime_error("FLE_BASALT_DENSE_FP4: unexpected type or shape of " + name + " in " + pfad + " (type " + std::to_string(it->second.type) + ")");
        f.clear();
        if (dst == nullptr) {
            f.seekg(0, std::ios::end);
            if (!f || (uint64_t) f.tellg() < daten + it->second.off + bytes) throw std::runtime_error("FLE_BASALT_DENSE_FP4: " + pfad + " is too short for " + name + " (an unfinished download?)");
            return;
        }
        f.seekg((std::streamoff) (daten + it->second.off));
        f.read(static_cast<char*>(dst), (std::streamsize) bytes);
        if (!f) throw std::runtime_error("FLE_BASALT_DENSE_FP4: " + pfad + " is too short for " + name);
    }
};

}  // namespace

bool dense_fp4_wanted() { return wert() != nullptr; }

// Called in build() before make_dense_i8(), while Layer::w* are still FLE's own tensors.
void Weights::make_dense_fp4() {
    const char* w = wert();
    if (w == nullptr) return;
    struct Item {
        const char* name;
        const void* src;
        int type;
        int64_t n_out, n_in;
        const void** dst;
        float* scale;
        int il;
    };
    std::vector<Item> items;
    const char* te = std::getenv("FLE_BASALT_DENSE_FP4_TEILE");
    const int teile = te != nullptr && *te != 0 ? std::atoi(te) : 3;
    for (Layer& L : layers) {
        if (L.il < 0) continue;
        if (!L.qsa && (teile & 1)) {
            items.push_back({"attn_qkv", L.wq, L.t_q, 8192, kEmbd, &L.fq, &L.fsq, L.il});
            items.push_back({"attn_gate", L.wz, L.t_z, 4096, kEmbd, &L.fz, &L.fsz, L.il});
            items.push_back({"ssm_out", L.wo, L.t_o, kEmbd, 4096, &L.fo, &L.fso, L.il});
        }
        if (L.qsa && (teile & 2)) items.push_back({"attn_q", L.wq, L.t_q, 8192, kEmbd, &L.fq, &L.fsq, L.il});
        if (L.qsa && (teile & 4)) items.push_back({"attn_output", L.wo, L.t_o, kEmbd, 4096, &L.fo, &L.fso, L.il});
    }
    if (items.empty()) return;
    size_t bytes = 0, groesste = 0;
    bool q8 = true;
    for (const Item& it : items) {
        const size_t b = K::fp4_rows_bytes(it.n_out, it.n_in);
        bytes += b;
        groesste = std::max(groesste, b);
        q8 = q8 && it.type == kQ8_0;
    }
    const bool datei = std::strcmp(w, "1") != 0;
    // a lever, not a part of the model: whatever goes wrong with it, the windows run on with the rows they have
    const auto ohne = [](const char* warum) {
        std::fprintf(stderr, "fle-basalt: %s: the decode windows keep their own projections (more memory traffic, same text quality or better; everything else runs as usual)\n", warum);
    };
    if (!datei && !q8) { ohne("FLE_BASALT_DENSE_FP4=1 rounds Q8_0 projections only; name a file with NVFP4 matrices instead"); return; }
    Gguf* g = nullptr;
    if (datei) {
        try {   // the whole file is looked at before a byte is allocated
            g = new Gguf(w);
            for (const Item& it : items) {
                const std::string name = "blk." + std::to_string(it.il) + "." + it.name;
                g->lies(name + ".scale", kF32, {1}, nullptr, 4);
                g->lies(name + ".weight", kNVFP4, {(uint64_t) it.n_in, (uint64_t) it.n_out}, nullptr, K::fp4_rows_bytes(it.n_out, it.n_in));
            }
        } catch (const std::exception& e) {
            delete g;
            ohne(e.what());
            return;
        }
    }
    const char* fr = std::getenv("FLE_BASALT_DENSE_FP4_FREI");
    const size_t rest = (size_t) std::max(0, fr != nullptr && *fr != 0 ? std::atoi(fr) : 2400) << 20;
    size_t frei = 0, ges = 0;
    cudaMemGetInfo(&frei, &ges);
    if (frei < bytes + groesste + rest) {
        std::fprintf(stderr, "fle-basalt: FLE_BASALT_DENSE_FP4: no room for the NVFP4 rows (%zu MiB, %zu MiB to stay free, %zu MiB free): the decode windows keep their projections\n", bytes >> 20,
                     rest >> 20, frei >> 20);
        delete g;
        return;
    }
    uint8_t* block = nullptr;
    double* sum = nullptr;
    uint8_t* tmp = nullptr;
    std::vector<uint8_t> h;
    try {
        ck(cudaMalloc((void**) &block, bytes), "NVFP4 rows");
        uint8_t* at = block;
        ck(cudaMalloc((void**) &sum, 32), "error sums");
        ck(cudaMemset(sum, 0, 32), "error sums");
        if (datei) {
            ck(cudaMalloc((void**) &tmp, groesste), "staging buffer");
            h.resize(groesste);
        }
        double schlimm = 0.0;
        std::string wo_schlimm;
        for (const Item& it : items) {   // everything on the default stream, the copies to the host wait for it
            const size_t b = K::fp4_rows_bytes(it.n_out, it.n_in);
            const int sb = (int) (it.n_out * (it.n_in / 256));
            const unsigned grid = (unsigned) ((sb + 255) / 256);
            const std::string name = "blk." + std::to_string(it.il) + "." + it.name;
            float S = 1.0f;
            if (datei) {
                g->lies(name + ".scale", kF32, {1}, &S, 4);
                g->lies(name + ".weight", kNVFP4, {(uint64_t) it.n_in, (uint64_t) it.n_out}, h.data(), b);
                ck(cudaMemcpy(tmp, h.data(), b, cudaMemcpyHostToDevice), "upload");
                fp4_packen_kernel<<<grid, 256>>>(tmp, at, sb);
            } else {
                const int n = sb * 8;
                float* m = reinterpret_cast<float*>(sum + 2);
                ck(cudaMemset(m, 0, 4), "largest value");
                fp4_groesst_kernel<<<64, 256>>>((const Q8Block*) it.src, n, m);
                ck(cudaMemcpy(&S, m, 4, cudaMemcpyDeviceToHost), "largest value");
                S = S > 0.0f && std::isfinite(S) ? S / (6.0f * 256.0f) : 1.0f;
                fp4_runden_kernel<<<grid, 256>>>((const Q8Block*) it.src, at, sb, S);
            }
            if (!std::isfinite(S)) throw std::runtime_error("FLE_BASALT_DENSE_FP4: the scale of " + name + " is not finite");
            if (it.type == kQ8_0) {   // against the tensor FLE loaded: a matrix in another order or of another model shows here
                double vor[2] = {0, 0}, nach[2] = {0, 0};
                ck(cudaMemcpy(vor, sum, 16, cudaMemcpyDeviceToHost), "error sums");
                fp4_abstand_kernel<<<grid, 256>>>((const Q8Block*) it.src, at, sb, S, sum);
                ck(cudaMemcpy(nach, sum, 16, cudaMemcpyDeviceToHost), "error sums");
                const double e = nach[1] > vor[1] ? std::sqrt((nach[0] - vor[0]) / (nach[1] - vor[1])) : 0.0;
                if (e > schlimm) { schlimm = e; wo_schlimm = name; }
                if (e > 0.5) throw std::runtime_error("FLE_BASALT_DENSE_FP4: " + name + " is not the matrix FLE loaded (relative difference " + std::to_string(e) + ")");
            }
            *it.dst = at;
            *it.scale = S;
            at += b;
        }
        double s2[2] = {0, 0};
        ck(cudaMemcpy(s2, sum, 16, cudaMemcpyDeviceToHost), "error sums");
        ck(cudaDeviceSynchronize(), "wait");   // the library's non-blocking streams do not wait for the default stream
        std::fprintf(stderr, "fle-basalt: dense projections as NVFP4 rows for the decode windows (FLE_BASALT_DENSE_FP4, parts %d, LOSSY): %zu matrices %s%s, %.1f MiB; relative difference to the loaded tensors "
                             "%.4f, at most %.4f (%s)\n",
                     teile, items.size(), datei ? "from " : "rounded from Q8_0 at load", datei ? w : "", bytes / 1048576.0, s2[1] > 0 ? std::sqrt(s2[0] / s2[1]) : 0.0, schlimm, wo_schlimm.c_str());
        allocs_.push_back(block);   // from here on the weights own it
        mem[kMemScratch] += bytes;
    } catch (const std::exception& e) {
        cudaDeviceSynchronize();
        if (sum != nullptr) cudaFree(sum);
        if (tmp != nullptr) cudaFree(tmp);
        if (block != nullptr) cudaFree(block);
        cudaGetLastError();
        delete g;
        for (Layer& L : layers) L.fq = L.fz = L.fo = nullptr;
        ohne(e.what());
        return;
    }
    cudaFree(sum);
    if (tmp != nullptr) cudaFree(tmp);
    delete g;
}

}  // namespace fle_basalt
