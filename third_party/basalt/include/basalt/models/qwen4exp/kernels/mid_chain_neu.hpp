// include/basalt/models/qwen4exp/kernels/mid_chain_neu.hpp - FLE code (MIT like the rest of FLE): newer builds of Basalt's GDN middle kernel
// beside mid_chain.hpp's, for the 2048-wide shape with Q8_0 or int8-row projections.  FLE_BASALT_MID_KERN: 0 = mid_chain.cu as before,
// 1 = Basalt v0.11.0's (an instance per window width, row scales and rows staged earlier), 2 = pull request #4057's (default; also the
// recurrence's reductions two at a time and the row tiles spread over the shared-memory banks).  The same outputs bit for bit, by upstream.
#pragma once

#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"

namespace basalt::kernels {

int mid_chain_neu_stufe();
/// Scratch and kernels for a type triple on the current device, every window width; outside a stream capture.  False: not built for it.
bool mid_chain_neu_ready(int n_embd, int type_q, int type_z, int type_o);
/// As mid_chain_supported.  The ordinals (MidChainArgs::ord) count within one build: a chain takes this one for all its layers or for none.
bool mid_chain_neu_supported(const MidChainArgs& a);
void mid_chain_neu(const MidChainArgs& a, void* stream);
/// The last n qkv tiles of every block of a coming layer's kernel into L2, as a small plain launch on `stream` (weights only, no output).  False: not with this build.
bool mid_chain_neu_vorab(int type_q, const void* wq, int n, void* stream);

}  // namespace basalt::kernels
