// fle_dense_fp4.h - FLE code (MIT like the rest of FLE): dense projections as NVFP4 rows for the decode windows (FLE_BASALT_DENSE_FP4): the GDN layers' qkv, z and out inside the
// fused middle kernel (mid_chain_pr4057.cuh), the attention layers' query and output projections in fle_fp4_dense.cu.
//
// FLE_BASALT_DENSE_FP4 = unset or 0 (default): off, nothing allocated.
//   1: rounded at load, on the card, from the tensors FLE has loaded (Q8_0): plain nearest rounding with the best group scale.  For timing and first looks; coarser than a
//      calibrated file.
//   a path: the matrices of that GGUF file (blk.N.attn_qkv / attn_gate / ssm_out / attn_q / attn_output .weight in NVFP4 with .scale; the first part of a split file will do).  The model FLE loaded
//      stays as it is; only the decode windows read these matrices.
// FLE_BASALT_DENSE_FP4_TEILE (mask, default 3): 1 the GDN layers (540 MiB for Tess; needs FLE_BASALT_MID_KERN=2, the default), 2 attn_q (90 MiB), 4 attn_output (45 MiB; the
//   matrix whose rounding shows most at its output, hence not in the default).
// LOSSY.  The prompt chain, FLE's own graph, K, V, the indexer and the shared expert keep their weights.
// A file that is missing, unfinished or of another model prints one line and leaves the windows as they were (since the release package: a small file of its own,
// tools/nvfp4-quant/window_file.py, listed as [[extra]] in the recipe).
// FLE_BASALT_DENSE_FP4_FREI (MiB, default 2400): what must stay free on the card after them (the int8 rows and the prompt chain are allocated later); otherwise the lever stays off.
#pragma once

namespace fle_basalt {

bool dense_fp4_wanted();   ///< FLE_BASALT_DENSE_FP4 is set and not 0

}  // namespace fle_basalt
