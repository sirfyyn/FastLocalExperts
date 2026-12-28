// src/models/qwen4exp/kernels/mid_chain_v11.cu - FLE: Basalt v0.11.0's GDN middle kernel (mid_chain_v11.cuh) at the 2048-wide shape, beside FLE's
// own older one; FLE_BASALT_MID_KERN picks (mid_chain_neu.hpp).  The defines are those of mid_chain_a3b.cu.
#define MID_VARIANT 1
#define MID_N 2048
#define MID_HV 32
#define MID_TUNED 0
#define MID_SPLIT -4
#define MID_NS mkmid_a3b_v11
#define MID_FN(x) x##_a3b_v11
#include "mid_chain_v11.cuh"

#include "basalt/kernels/fle_fp4_rows.hpp"
#include "basalt/kernels/fle_schalter.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain_neu.hpp"

namespace basalt::kernels {

void mid_chain_init_a3b_pr4057();
void mid_chain_ready_a3b_pr4057(int n_embd, int type_q, int type_z, int type_o, bool stamps);
bool mid_chain_supported_a3b_pr4057(const MidChainArgs& a);
void mid_chain_a3b_pr4057(const MidChainArgs& a, void* stream);
bool mid_chain_vorab_a3b_pr4057(int type_q, const void* wq, int n, void* stream);

int mid_chain_neu_stufe() {
    static const int stufe = fle_schalter("FLE_BASALT_MID_KERN", 2);
    return stufe < 0 ? 0 : stufe > 2 ? 2 : stufe;
}

bool mid_chain_neu_ready(int n_embd, int type_q, int type_z, int type_o) {
    if (mid_chain_neu_stufe() == 0 || n_embd != 2048 || type_q != type_z || type_q != type_o) return false;
    if (type_q != 8 && type_q != kNativeI8Row && !(type_q == kFleFp4Row && mid_chain_neu_stufe() == 2)) return false;
    if (mid_chain_neu_stufe() == 1) {
        mid_chain_init_a3b_v11();
        mid_chain_ready_a3b_v11(n_embd, type_q, type_z, type_o, false);
    } else {
        mid_chain_init_a3b_pr4057();
        mid_chain_ready_a3b_pr4057(n_embd, type_q, type_z, type_o, false);
    }
    return true;
}

bool mid_chain_neu_supported(const MidChainArgs& a) {
    return mid_chain_neu_stufe() == 1 ? mid_chain_supported_a3b_v11(a) : mid_chain_neu_stufe() == 2 && mid_chain_supported_a3b_pr4057(a);
}

void mid_chain_neu(const MidChainArgs& a, void* stream) {
    if (mid_chain_neu_stufe() == 1) mid_chain_a3b_v11(a, stream);
    else mid_chain_a3b_pr4057(a, stream);
}

bool mid_chain_neu_vorab(int type_q, const void* wq, int n, void* stream) {
    return mid_chain_neu_stufe() == 2 && mid_chain_vorab_a3b_pr4057(type_q, wq, n, stream);
}

}  // namespace basalt::kernels
