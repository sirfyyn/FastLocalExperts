#pragma once
// FLE_MOE_PF (P1): eigener MoE-Prefill-Kern fuer MUL_MAT_ID, siehe fle-moe-pf.cu.
// Standard aus. FLE_MOE_PF=1 schaltet ein (Schritt 2), FLE_MOE_PF=2 zusaetzlich gate+up+SwiGLU verschmolzen (Schritt 3), FLE_MOE_PF_MIN (Vorgabe 64) ist die Schwelle in Token je Ubatch.
#include "common.cuh"

#define FLE_MOE_PF_MIN_DEF 64

bool fle_moe_pf_passt(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);
void fle_moe_pf_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);
// FLE_MOE_PF=2 (Bauplan-Schritt 3): gate + up + SwiGLU in einem Kern; true, wenn die drei Knoten erledigt sind. i_glu ist der Index
// des GLU-Knotens im Graph. Der GLU-Speicher haelt danach das down-Eingangsformat statt F32; der down-MUL_MAT_ID liest es direkt.
bool fle_moe_pf_glu(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i_glu, const ggml_tensor * gate, const ggml_tensor * up,
        const ggml_tensor * glu);
