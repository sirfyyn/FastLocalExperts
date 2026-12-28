// src/models/qwen4exp/kernels/mid_chain_pr4057.cu - FLE: pull request #4057's GDN middle kernel (mid_chain_pr4057.cuh) at the 2048-wide shape, beside FLE's
// own older one; FLE_BASALT_MID_KERN picks (mid_chain_neu.hpp).  The defines are those of mid_chain_a3b.cu.
#define MID_VARIANT 1
#define MID_N 2048
#define MID_HV 32
#define MID_TUNED 0
#define MID_SPLIT -4
#define MID_NS mkmid_a3b_pr4057
#define MID_FN(x) x##_a3b_pr4057
#include "mid_chain_pr4057.cuh"
