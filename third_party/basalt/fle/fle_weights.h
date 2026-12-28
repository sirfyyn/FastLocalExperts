// fle_weights.h - FLE code (MIT like the rest of FLE), M2d step S1: Basalt's decode weights built from FLE's loaded tensors.
//
// Input is a table of device pointers + shapes (FLE's tensors, Tess names as in the GGUF), no file.  Dense Q8_0 / F32 / BF16 tensors are used in
// place; only these are converted into new device memory:
//   hc8 (int8 + f16 scales) from the F16 hyper-connection matrices (down/inject: 32 values per scale, up: 16),
//   router and shared-expert gate F32 -> BF16, ssm_beta_alpha Q8_0 -> BF16 (beta = rows 0..31, alpha = rows 32..63),
//   ple_key / ple_value Q8_0 -> BF16, a few small tables (expert residence, q8_1 scratch).
// The routed experts are NOT copied: NativeExpertLayout (patch b1) points the kernels at FLE's three stacked tensors.
//
// P3 (Marble): the dense projections outside the experts keep the type FLE loaded (Layer::t_*, Head::t_out) instead of having to be Q8_0, where
// Basalt has the kernel for exactly that role: GDN qkv+z / ssm_out the mid chain's types (Q8_0, Q4_K, Q5_K, Q6_K, IQ3_S, IQ4_XS; all three Q8_0 or
// none), QSA q / o, shared expert and output.weight every native_mmvq type, QSA k / v also BF16 (bf16_gemv on the float rows, as the indexer).
// ssm_beta_alpha and ple_key / ple_value BF16 are used in place (Q8_0: converted as before), ple_conv1d BF16 -> an F16 copy, output_hc_* BF16 -> hc8.
// Any other type is refused at build time with the tensor's name (FLE goes on alone), never passed on as Q8_0.
//
// Layouts follow the M1/M2 loaders of the Basalt port: that code read the GGUF file; this reads FLE's tensors.
// Uses Basalt types (MIT, Copyright (c) 2026 Jesús Gulfo; originated in Strata, MIT).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "fle_basalt.h"
#include "fle_hc_fp8.h"

#include "basalt/kernels/fle_fp4_rest.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/ple.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"

namespace fle_basalt {

constexpr int kEmbd = 2048, kHc = 4, kLr = 256, kHcDim = kHc * kEmbd, kHv = 32, kExperts = 256, kFf = 512, kLayers = 40;
constexpr int kQ8_0 = 8, kQ4K = 12, kQ5K = 13, kQ6K = 14, kIQ3S = 21, kIQ4XS = 23, kF32 = 0, kF16 = 1, kBF16 = 30;   // ggml types
const char* type_name(int t);   ///< P3: short ggml type name for the messages ("Q8_0", "Q4_K", ...; "type N" otherwise)

void set_last_error(const std::string& s);   ///< text for fle_basalt_last_error() (thread-local)

/// Where the extra device memory went (MiB in the report).
enum MemCat { kMemHc8 = 0, kMemRouter, kMemShexpGate, kMemBetaAlpha, kMemPle, kMemExpertTables, kMemScratch, kMemMtp, kMemCats };
const char* mem_cat_name(int c);

struct HcMat {
    const void* key = nullptr;         ///< what HcFusedArgs::w_down / w_up / w_inject must hold (the copy's own address)
    const int8_t* q = nullptr;
    const uint16_t* s = nullptr;
    int rows = 0, cols = 0, srow = 0, g = 32;
    size_t bytes = 0;
};
struct HcHalf {
    const float* norm = nullptr;       ///< F32 [8192], FLE's tensor in place
    HcMat down, inject, up;
};

/// The routed experts of one layer as FLE keeps them.
struct Experts {
    basalt::kernels::NativeExpertLayout L;   ///< stacked layout (g_base, g_stride, d_delta; up_off, down_off = distances to the gate tensor)
    int gu_type = -1, up_type = -1, d_type = -1;
    const uint8_t* gate = nullptr;            ///< FLE's ffn_gate_exps (expert e at gate + e * g_stride) = ResidentPlanArgs::cache_base
    const uint8_t *up = nullptr, *down = nullptr;
    uint64_t g_stride = 0, u_stride = 0, d_stride = 0;
    int32_t* res = nullptr;                   ///< device [256], res[e] = e (Marble MoE: slot in the group's banks or -1, a row of MoeStage::res_all)
    unsigned long long* slot_off = nullptr;   ///< device [256], e * g_stride (Marble MoE: nullptr, the plan takes gate bank + slot * g_stride)
    // Marble MoE (FLE_BASALT_MOE_CACHE=1): gate / up / down are FLE's banks of the group, the host experts are read by the device for misses
    bool stage = false;
    const uint8_t *hg = nullptr, *hu = nullptr, *hd = nullptr;   ///< device-visible pointers of the host experts (page-locked)
    int own_off = 0, n_slots = 0, grp = 0;
    // fp4 variant (fle_nvfp4.cu): experts in NVFP4 (ggml type 40), all resident on the card
    const float* nv_scale = nullptr;          ///< NVFP4: device [256][4]: matrix scales of gate, up, down, 0 (nullptr: not NVFP4)
    bool nvfp4 = false;
    bool nv_unit = false;                     ///< NVFP4: every matrix scale is 1 (no .scale tensors)
    basalt::kernels::rest::Rest rest;         ///< NVFP4: the experts' second weight terms, FLE's .rest2 tensors in place (FLE_BASALT_NVFP4_REST)
};

/// Marble MoE: the device mirror of FLE's MoE cache and the staging state (one per Weights, all cached layers)
struct MoeStage {
    bool on = false;
    fle_basalt_moecache_ctl* ctl = nullptr;   ///< FLE's control block (page-locked host memory), read and written by the host side
    int n_slot_words = 0, n_groups = 0;
    int32_t* res_all = nullptr;   ///< device [kLayers][kExperts]
    int32_t* own = nullptr;       ///< device [n_slot_words], key il * 256 + e or -1
    uint8_t* ref = nullptr;       ///< device [n_slot_words], CLOCK reference bits
    uint32_t* hand = nullptr;     ///< device [n_groups], CLOCK hands
    int32_t* copy_list = nullptr; ///< device [1 + 2 * kExperts]: n, then (e, slot) of the layer being planned
    int32_t* dlog = nullptr;      ///< device [log_cap][2]
    uint32_t* dlog_n = nullptr;   ///< device [4]: fills, over, stage errors
    uint32_t log_cap = 0;
    // Marble V5c, Basalt side (FLE_BASALT_MOE_HYBRID=1, LOSSY): thin misses computed by FLE's CPU pool (fle_basalt_moehybrid_box)
    uint8_t* box_dev = nullptr;          ///< device view of the job box (page-locked mapped host memory); nullptr = off
    int32_t* res_plan = nullptr;         ///< device [kExperts]: res of the layer being planned, -2 = computed on the CPU
    uint32_t* hyb_ctr = nullptr;         ///< device [4]: job counter, job of the layer being planned (0 = none), its entries
    int32_t* hyb_ent = nullptr;          ///< device [max_ent]: the entries of that job
    int hyb_max_rows = 0, hyb_max_ent = 0, hyb_max_tok = 0;
    unsigned long long hyb_timeout_ns = 0;
};

struct Layer {
    int il = -1;
    bool qsa = false;
    HcHalf attn, ffn;
    // GDN
    const void *wq = nullptr, *wz = nullptr, *wo = nullptr;   ///< FLE's tensors in place, types t_q / t_z / t_o (QSA: wq = attn_q, wk, wv; wo = attn_output)
    const void *wk = nullptr, *wv = nullptr;
    int t_q = kQ8_0, t_z = kQ8_0, t_o = kQ8_0, t_k = kQ8_0, t_v = kQ8_0;   ///< P3: ggml types of wq / wz / wo / wk / wv (t_k, t_v: BF16 = bf16_gemv)
    const uint16_t *w_beta = nullptr, *w_alpha = nullptr;     ///< BF16 [32][2048] each (own copy from Q8_0, or P3: FLE's BF16 tensor in place)
    const float *conv_w = nullptr, *dt = nullptr, *ssm_a = nullptr, *gamma = nullptr;
    const void *fq = nullptr, *fz = nullptr, *fo = nullptr;   ///< FLE_BASALT_DENSE_FP4: wq / wz / wo as NVFP4 rows for the decode windows (nullptr: off; attention layers: fq = attn_q, fo = attn_output), matrix scales fsq / fsz / fso
    float fsq = 1.0f, fsz = 1.0f, fso = 1.0f;
    // QSA
    const float *q_norm = nullptr, *k_norm = nullptr, *iq_norm = nullptr, *ik_norm = nullptr;
    const uint16_t *iq_proj = nullptr, *ik_proj = nullptr;    ///< BF16, FLE's tensors in place
    // MoE
    const uint16_t* router = nullptr;                          ///< BF16 [256][2048] (own copy)
    const uint16_t* shexp_gate = nullptr;                      ///< BF16 [2048] (own copy)
    basalt::kernels::NativeSharedWeights shexp;                ///< gate/up/down in place (P3: any native_mmvq type), .q8_1 = own scratch
    Experts experts;
    uint64_t router_inexact = 0, shexp_gate_inexact = 0;       ///< F32 values whose low 16 bits were not zero (0 = BF16 conversion lossless)
};

struct Head {
    HcHalf hc;                                                 ///< output_hc_{norm,down,up}; inject unused
    const void* w = nullptr;                                   ///< output.weight in place (type t_out)
    int t_out = kQ8_0;                                         ///< P3: any native_mmvq type
    const void* embd = nullptr;                                ///< token_embd.weight [2048][248320] in place, if FLE keeps it on the device
    const void* embd_host = nullptr;                           ///< else FLE's host copy (not read by the weight builder)
    int embd_type = kQ8_0;                                     ///< P3: FLE's type (the decode path takes FLE's rows; only fle_check reads the table)
    size_t embd_row_bytes = 2176;
    int64_t n_vocab = 248320;
};

/// V2 (Marble): the extra parts of the MTP draft layer (blk.40 of the draft file, FLE's graph_mtp, qwen4exp.cpp): the layer itself is a QSA Layer.
/// Input of a row: e = rms(token_embd[tok]) * enorm (2048), h = per stream rms(R_s) * hnorm[s] (4 x 2048, FLE's per-stream convention),
/// res = eh_proj([e ; h_s]) per stream = eh_e * e + eh_h * h_s (eh_proj split at the block boundary into its e and h halves, Q8_0 [2048][2048] each).
struct MtpNextn {
    int eh_type = kQ8_0, out_type = kQ8_0, embd_type = kQ8_0;   ///< ggml types of eh_e / eh_h, out_w and embd / embd_host
    const void* eh_e = nullptr;          ///< eh_type [2048 rows][2048] (own copy: blocks 0..63 of each eh_proj row)
    const void* eh_h = nullptr;          ///< Q8_0 [2048 rows][2048] (own copy: blocks 64..127)
    const float* enorm = nullptr;        ///< F32 [2048], in place
    const float* hnorm = nullptr;        ///< F32 [4][2048], in place
    HcHalf head;                         ///< nextn.hc_head_{norm,down,up} (final mixer of the draft layer); inject unused
    const void* out_w = nullptr;         ///< output.weight (out_type) of the draft file, in place
    bool out_host = false;               ///< out_w is host memory: only the shortlist on the device can be multiplied
    const void* embd = nullptr;          ///< token_embd.weight of the draft file on the device, if there
    const void* embd_host = nullptr;     ///< else its host copy
};

struct TensorRef {
    const void* data = nullptr;
    int type = -1;
    int64_t ne[4] = {1, 1, 1, 1};
    uint64_t nbytes = 0;
};

class Weights {
public:
    Weights(int gpu, const fle_basalt_model_ptrs& mp);
    ~Weights();
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;

    /// Builds layers [il0, il1) (default all 40), the head and the PLE block of layer 1.  Throws std::runtime_error with the reason.
    void build(int il0 = 0, int il1 = kLayers, bool head = true, bool ple = true);
    /// V2: builds the MTP draft layer (blk.40.* incl. nextn.*, output.weight, token_embd.weight) from a draft model's table.  Throws on failure.
    void build_mtp();
    void make_dense_fp4();               ///< FLE_BASALT_DENSE_FP4: NVFP4 rows of the GDN layers' projections for the decode windows (before make_dense_i8; fle_dense_fp4.cu)
    void make_dense_i8();                ///< FLE_BASALT_DENSE_I8=1|2: int8 rows of the layers' dense projections (end of build(); fle_dense_i8.cu)

    std::vector<Layer> layers;
    Head head;
    Layer mtp;                           ///< V2: the draft layer (il 40), built by build_mtp
    MtpNextn nextn;
    basalt::kernels::PleWeights ple1;
    std::vector<HcF8> hc_f8;             ///< FLE_BASALT_HC_FP8=1: E4M3 rows of each half ([il * 2 + half]; empty: off), read by the decode windows and the prompt chain
    uint64_t mem[kMemCats] = {};
    uint64_t hc8_bytes_total = 0;
    std::map<const void*, const void*> i8_planes;   ///< FLE_BASALT_DENSE_I8: FLE's dense tensor (or the first row of its part) -> its int8 rows (fle_dense_i8.cu)
    uint64_t dense_i8_total = 0;
    const void* i8_plane(const void* w) const { auto it = i8_planes.find(w); return it == i8_planes.end() ? nullptr : it->second; }
    uint64_t ple_conv_inexact = 0;       ///< P3: BF16 ple_conv1d values the F16 copy does not hold exactly (0 = lossless)
    std::map<std::string, std::map<int, int>> role_types;   ///< P3: dense role -> ggml type -> tensor count (report)
    int gpu;
    MoeStage stage;                      ///< Marble MoE: on when the table carries "fle.moecache.ctl"

    std::string report() const;
    std::string types_line() const;   ///< P3: "dense types (P3): role [type xN ...] ..." (fle_basalt_init prints it once)
    const TensorRef* find(const std::string& name) const { auto it = t_.find(name); return it == t_.end() ? nullptr : &it->second; }   ///< V2: checks

private:
    std::map<std::string, TensorRef> t_;
    std::vector<void*> allocs_;
    std::vector<const void*> fp8_keys_;   ///< what make_hc_fp8 registered
    std::vector<const void*> hc8_keys_;   ///< the 8-bit hyper-connection copies of this model: the destructor returns them
    void make_hc_fp8();                   ///< end of build() (fle_hc_fp8.cu)
    void drop_hc_fp8();

    const TensorRef& tensor(const std::string& name, int type, std::initializer_list<int64_t> ne) const;
    const TensorRef& tensor_any(const std::string& name) const;
    const TensorRef& tensor_n(const std::string& name, int type, int64_t n_elements) const;   ///< V2: any shape with this many elements, on this GPU
    void* dalloc(size_t bytes, MemCat c, const char* what);
    HcMat make_hc8(const void* f16_dev, int rows, int cols, int g, const char* what);
    HcMat make_hc8_q8_0(const void* q8_dev, int rows, int cols, int g, const char* what);   ///< V2: hc8 from Q8_0 rows (codes and scales taken over, lossless)
    HcMat make_hc8_any(const TensorRef& t, size_t row_off, int rows, int cols, int g, const char* what);   ///< F16, BF16 (P3) or Q8_0 source, rows from row_off
    HcMat make_hc8_bf16(const void* bf16_dev, int rows, int cols, int g, const char* what);   ///< P3: hc8 from BF16 (the F16 quantizer with a BF16 read)
    const TensorRef& dense(const std::string& name, const char* role, std::initializer_list<int64_t> ne, bool bf16_ok = false);   ///< P3: a projection whose type native_mmvq takes (or BF16)
    void note_type(const char* role, int type) { ++role_types[role][type]; }
    void build_layer(int il);
    void build_layer_into(int il, Layer& L);
    void build_hc_half(int il, bool attn, HcHalf& H);
    void build_moe(int il, Layer& L);
    void build_experts(int il, Experts& E);
    bool build_experts_nvfp4(int il, Experts& E);    ///< fp4 variant (fle_nvfp4.cu): false if layer il's experts are not NVFP4
    void build_rest_nvfp4(int il, Experts& E);       ///< ... the second weight terms of its experts, where the file has them
    bool build_experts_cached(int il, Experts& E);   ///< Marble MoE: false if layer il has no "fle.moecache.blk.N.*" entries
    void build_stage();                              ///< Marble MoE: MoeStage from "fle.moecache.ctl" (before the layers)
    const uint8_t* host_dev(const TensorRef& t, const std::string& name) const;   ///< Marble MoE: device pointer of a page-locked host tensor
    void build_head();
    void build_ple(int il);
    const uint16_t* f32_to_bf16(const TensorRef& t, int64_t n, MemCat c, uint64_t& inexact, const char* what);
    const uint16_t* q8_0_to_bf16(const TensorRef& t, int rows, int n, MemCat c, const char* what);
    const uint16_t* q6_k_to_bf16(const TensorRef& t, int rows, int n, MemCat c, const char* what);   ///< 24-GB-Quants: ssm_beta_alpha in Q6_K
};

}  // namespace fle_basalt

namespace fle_basalt {
struct Shadow;                    // S2a, fle_shadow.cu
void shadow_free(Shadow* s);
/// Marble MoE (fle_shadow.cu): before a window, mirror FLE's slot maps when ctl->gen changed (stream nullptr: synchronous)
void stage_mirror(Weights& W, void* stream);
/// Marble MoE: after a window (stream synchronized), hand the fills to FLE (ctl->log) and reset the device log; returns stage errors
uint32_t stage_report(Weights& W);
}  // namespace fle_basalt

struct fle_basalt_ctx {
    int     gpu       = 0;
    int64_t n_cells   = 0;
    int     shape_ref = -1;   // the value written to active_shape_index_ref()
    fle_basalt::Weights* w = nullptr;
    fle_basalt::Shadow* sh = nullptr;   // S2a: arena + buffers of the shadow mode, made at the first hand-over
    fle_basalt::Weights* wm = nullptr;  // V2 (Marble): the MTP draft layer from the draft model's tensors (fle_basalt_mtp_init)
};
