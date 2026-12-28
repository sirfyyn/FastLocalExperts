// Adapted from Basalt include/basalt/models/qwen4exp/kernels/native_qsa.hpp @ 07bf510c (MIT, Copyright (c) 2026 Jesús Gulfo; originated in Strata, MIT)
#pragma once

namespace basalt::kernels {

// Pinned single-token CUDA F32 arithmetic from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d. No allocation or synchronization;
// both functions require a nonnull caller-owned stream and four-byte alignment.
// Positive dimensions with n_cols*n_rows (or head_dim*n_head) <= INT_MAX.
// Finite inputs and finite intermediate sums/products are caller preconditions.

// Contiguous input/output [n_cols,n_rows], gamma[n_cols] broadcast over rows.
// Each row has independent RMS statistics. Exact output==input is supported;
// otherwise all three spans must be disjoint. Epsilon must be finite and >= 0;
// epsilon==0 additionally requires a nonzero sum of squares in every row.
// Pinned 256-thread (width<1024) or 1024-thread XOR reduction, (scale*x)*gamma.
void native_qsa_rms_norm_weighted(const float* input, const float* gamma, float* output,
                                  int n_cols, int n_rows, float epsilon, void* stream);

// FLE (the draft layer's inputs, FLE_BASALT_MTP_EIN): in one launch the T rows a [T][n_cols] with ga [n_cols] into oa, and the T * n_st rows
// b [T][n_st][n_cols], stream s of every row with gb [n_st][n_cols] row s, into ob.  Width >= 1024; every row's bits are those of
// native_qsa_rms_norm_weighted on it.  All spans disjoint.
void native_qsa_rms_norm_zwei(const float* a, const float* ga, float* oa, const float* b, const float* gb, float* ob,
                              int n_cols, int T, int n_st, float epsilon, void* stream);

// attn/output [head_dim,n_head]; q_full [2*head_dim,n_head], each row is
// [query channels, gate channels]. Output is attn*sigmoid(second-half gate).
// Exact output==attn is supported; all other spans must be disjoint.
void native_qsa_gate_apply(const float* attn, const float* q_full, float* output,
                           int n_head, int head_dim, void* stream);

} // namespace basalt::kernels
