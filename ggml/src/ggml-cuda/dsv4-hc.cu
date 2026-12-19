#include "common.cuh"
#include "dsv4-hc.cuh"


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the SCALE -> SIGMOID -> SCALE chain
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst->src[2];

    const float gate_in  = gated ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}


// ---- FLE: low-rank projection of the qwen4exp hyper-connection (ggml_fle_hc_lr_a / ggml_fle_hc_lr_b, see ggml.h) ----
// Small batches (n_tokens <= 8). Weights (Q8_0 or BF16) are dequantized in registers and multiplied with F32 activations
// (no Q8_1 quantization of the activation). One "block" below is 32 consecutive elements of a weight row; a lane owns one element of it.
#define FLE_LR_MAXTOK 8

struct fle_lr_q8_0 {
    typedef block_q8_0 blk;
    static __device__ __forceinline__ float get(const char * row, int b, int lane) {
        const block_q8_0 * wb = (const block_q8_0 *) row + b;
        return __half2float(wb->d) * (float) wb->qs[lane];
    }
};

struct fle_lr_bf16 {
    static __device__ __forceinline__ float get(const char * row, int b, int lane) {
        return __bfloat162float(((const nv_bfloat16 *) row)[b * QK8_0 + lane]);
    }
};

static __device__ __forceinline__ float fle_lr_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }
    return v;
}

static __device__ __forceinline__ float fle_hc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));   // like op_sigmoid in unary.cu
}

// Kernel A: FLE_LR_R rows of the merged [hc_down | hc_inject] weight per block. Each warp takes every eighth block of the rows;
// the activation is loaded once per block and used for all rows of the group (less L2 traffic), the weight loads are independent (many in flight at once).
// Rows below r get silu(scale*dot), the hc inject rows scale*dot.
template <typename TW, int FLE_LR_R>
static __global__ void __launch_bounds__(256) fle_hc_lr_a_f32(
        const float * xn,
        const char * w,
        float * dst,
        int64_t k,
        int n_rows,
        int r,
        int nt,
        int64_t sxn1,
        int64_t snbw1,
        int64_t sd1,
        float scale) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = blockIdx.x * FLE_LR_R;

    float acc[FLE_LR_R][FLE_LR_MAXTOK];
#pragma unroll
    for (int rr = 0; rr < FLE_LR_R; ++rr) {
#pragma unroll
        for (int t = 0; t < FLE_LR_MAXTOK; ++t) {
            acc[rr][t] = 0.0f;
        }
    }

    const int nb = (int) (k / QK8_0);
#pragma unroll 4
    for (int b = warp; b < nb; b += 8) {
        float xv[FLE_LR_MAXTOK];
#pragma unroll
        for (int t = 0; t < FLE_LR_MAXTOK; ++t) {
            xv[t] = t < nt ? xn[t * sxn1 + b * QK8_0 + lane] : 0.0f;
        }
#pragma unroll
        for (int rr = 0; rr < FLE_LR_R; ++rr) {
            if (row0 + rr < n_rows) {
                const float wq = TW::get(w + (int64_t) (row0 + rr) * snbw1, b, lane);
#pragma unroll
                for (int t = 0; t < FLE_LR_MAXTOK; ++t) {
                    acc[rr][t] = fmaf(wq, xv[t], acc[rr][t]);
                }
            }
        }
    }

    __shared__ float red[8][FLE_LR_R][FLE_LR_MAXTOK];
#pragma unroll
    for (int rr = 0; rr < FLE_LR_R; ++rr) {
#pragma unroll
        for (int t = 0; t < FLE_LR_MAXTOK; ++t) {
            const float v = fle_lr_warp_sum(acc[rr][t]);
            if (lane == 0) {
                red[warp][rr][t] = v;
            }
        }
    }
    __syncthreads();

    if (tid < FLE_LR_R * FLE_LR_MAXTOK) {
        const int rr = tid % FLE_LR_R;
        const int t  = tid / FLE_LR_R;
        const int row = row0 + rr;
        if (t < nt && row < n_rows) {
            float sum = 0.0f;
#pragma unroll
            for (int ww = 0; ww < 8; ++ww) {
                sum += red[ww][rr][t];
            }
            float x = sum * scale;
            if (row < r) {
                x = x / (1.0f + expf(-x));     // like ggml_cuda_op_silu_single
            }
            dst[(int64_t) t * sd1 + row] = x;
        }
    }
}

// Kernel B: one warp per output column j (8 columns per block): all blocks of the hc rows (up to 4 x 16) are loaded first (independent loads), then follow the dot products with lo from shared memory,
// then sigmoid, product with xn, sum over the streams (fixed order) and scaling.
template <typename TW>
static __global__ void __launch_bounds__(256) fle_hc_lr_b_f32(
        const float * xn,
        const float * a,
        const char * w_up,
        float * dst,
        int n_embd,
        int hc,
        int r,
        int nt,
        int64_t sxn1,
        int64_t sa1,
        int64_t snbw1,
        int64_t sd1,
        float scale) {
    ggml_cuda_pdl_lc();
    __shared__ float slo[FLE_LR_MAXTOK][512];
    ggml_cuda_pdl_sync();

    for (int idx = threadIdx.x; idx < nt * r; idx += 256) {
        const int t = idx / r;
        const int i = idx - t * r;
        slo[t][i] = a[(int64_t) t * sa1 + i];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int j    = blockIdx.x * 8 + warp;
    if (j >= n_embd) {
        return;
    }

    const int nb = r / QK8_0;
    float wq[4][16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const char * wr = w_up + ((int64_t) c * n_embd + j) * snbw1;
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            wq[c][b] = (c < hc && b < nb) ? TW::get(wr, b, lane) : 0.0f;
        }
    }

    float g[4][FLE_LR_MAXTOK];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int t = 0; t < FLE_LR_MAXTOK; ++t) {
            g[c][t] = 0.0f;
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            if (c < hc && b < nb) {
#pragma unroll
                for (int t = 0; t < FLE_LR_MAXTOK; ++t) {
                    if (t < nt) {
                        g[c][t] = fmaf(wq[c][b], slo[t][b * QK8_0 + lane], g[c][t]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int t = 0; t < FLE_LR_MAXTOK; ++t) {
            if (c < hc && t < nt) {
                g[c][t] = fle_lr_warp_sum(g[c][t]);
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < FLE_LR_MAXTOK; ++t) {
            if (t < nt) {
                const float * x = xn + (int64_t) t * sxn1;
                float s = __fmul_rn(x[j], fle_hc_sigmoid(g[0][t]));
#pragma unroll
                for (int c = 1; c < 4; ++c) {
                    if (c < hc) {
                        s = __fadd_rn(s, __fmul_rn(x[c * n_embd + j], fle_hc_sigmoid(g[c][t])));
                    }
                }
                dst[(int64_t) t * sd1 + j] = __fmul_rn(s, scale);
            }
        }
    }
}

void ggml_cuda_op_fle_hc_lr_a(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * xn = dst->src[0];
    const ggml_tensor * w  = dst->src[1];

    GGML_ASSERT(xn->type == GGML_TYPE_F32);
    GGML_ASSERT(w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    float scale;
    int   hc;
    memcpy(&scale, (const float *)   dst->op_params + 0, sizeof(float));
    memcpy(&hc,    (const int32_t *) dst->op_params + 1, sizeof(int));

    const int64_t k      = xn->ne[0];
    const int     nt     = (int) xn->ne[1];
    const int     n_rows = (int) w->ne[1];
    const int     r      = n_rows - hc;

    GGML_ASSERT(nt <= FLE_LR_MAXTOK);
    GGML_ASSERT(k % QK8_0 == 0);

    // rows per block: as many as keep at least two blocks per SM busy (the weight is read once, the activation is shared by the rows of a block)
    const int n_sm = ggml_cuda_info().devices[ctx.device].nsm;
    const int R    = (n_rows + 3) / 4 >= 2 * n_sm ? 4 : (n_rows + 1) / 2 >= 2 * n_sm ? 2 : 1;

    const dim3 block_dims(256, 1, 1);
    const dim3 grid_dims((unsigned) ((n_rows + R - 1) / R), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float *) xn->data, (const char *) w->data, (float *) dst->data,
                k, n_rows, r, nt,
                (int64_t) (xn->nb[1] / sizeof(float)), (int64_t) w->nb[1], (int64_t) (dst->nb[1] / sizeof(float)),
                scale);
    };
    if (w->type == GGML_TYPE_Q8_0) {
        if      (R == 4) { launch(fle_hc_lr_a_f32<fle_lr_q8_0, 4>); }
        else if (R == 2) { launch(fle_hc_lr_a_f32<fle_lr_q8_0, 2>); }
        else             { launch(fle_hc_lr_a_f32<fle_lr_q8_0, 1>); }
    } else {
        if      (R == 4) { launch(fle_hc_lr_a_f32<fle_lr_bf16, 4>); }
        else if (R == 2) { launch(fle_hc_lr_a_f32<fle_lr_bf16, 2>); }
        else             { launch(fle_hc_lr_a_f32<fle_lr_bf16, 1>); }
    }
}

void ggml_cuda_op_fle_hc_lr_b(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * xn   = dst->src[0];
    const ggml_tensor * a    = dst->src[1];
    const ggml_tensor * w_up = dst->src[2];

    GGML_ASSERT(xn->type == GGML_TYPE_F32);
    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(w_up->type == GGML_TYPE_Q8_0 || w_up->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    int   hc;
    float scale;
    memcpy(&hc,    (const int32_t *) dst->op_params + 0, sizeof(int));
    memcpy(&scale, (const float *)   dst->op_params + 1, sizeof(float));

    const int n_embd = (int) dst->ne[0];
    const int nt     = (int) dst->ne[1];
    const int r      = (int) w_up->ne[0];

    GGML_ASSERT(nt <= FLE_LR_MAXTOK);
    GGML_ASSERT(hc <= 4);
    GGML_ASSERT(r <= 512 && r % QK8_0 == 0);

    const dim3 block_dims(256, 1, 1);
    const dim3 grid_dims((unsigned) ((n_embd + 7) / 8), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = w_up->type == GGML_TYPE_Q8_0 ? fle_hc_lr_b_f32<fle_lr_q8_0> : fle_hc_lr_b_f32<fle_lr_bf16>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) xn->data, (const float *) a->data, (const char *) w_up->data, (float *) dst->data,
            n_embd, hc, r, nt,
            (int64_t) (xn->nb[1] / sizeof(float)), (int64_t) (a->nb[1] / sizeof(float)), (int64_t) w_up->nb[1],
            (int64_t) (dst->nb[1] / sizeof(float)),
            scale);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// FLE_HC_PF (Tess prefill, 10.12.2026): one block per token, r' in shared memory (hc*n_embd floats), the norm per stream reduced in a fixed order.
// A: xn as F16 for the cuBLAS GEMM. B: r' (F32) and the gated stream mean (as dsv4_hc_pre_gated).

template <bool is_b>
static __global__ void __launch_bounds__(256) fle_hc_pf_f32(
        const float * residual, const float * x, const float * inject, const float * w_norm, const float * gate,
        void * dst, const int n_embd, const int hc, const int nt,
        const int64_t sr2, const int64_t sx1, const int64_t si0, const int64_t si1, const int64_t sg1,
        const float eps, const float scale) {
    extern __shared__ float s_r[];               // hc*n_embd
    __shared__ float s_part[4][8];               // per stream, per warp
    __shared__ float s_rs[4];

    ggml_cuda_pdl_lc();
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    ggml_cuda_pdl_sync();

    const float * rt = residual + t*sr2;
    const float * xt = x + t*sx1;

    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int h = 0; h < hc; ++h) {
        const float raw = inject[h*si0 + t*si1];
        const float p   = 2.0f * (1.0f / (1.0f + expf(-raw)));
        for (int i = tid; i < n_embd; i += 256) {
            float v = xt[i] * p;
            v += rt[h*n_embd + i];
            s_r[h*n_embd + i] = v;
            part[h] += v*v;
        }
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float v = warp_reduce_sum<32>(part[h]);
        if (lane == 0) {
            s_part[h][warp] = v;
        }
    }
    __syncthreads();
    if (tid < hc) {
        float ss = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            ss += s_part[tid][w];
        }
        s_rs[tid] = rsqrtf(ss / n_embd + eps);
    }
    __syncthreads();

    if constexpr (!is_b) {
        half * d = (half *) dst + (int64_t) t*hc*n_embd;
        for (int k = tid; k < hc*n_embd; k += 256) {
            d[k] = __float2half((s_rs[k / n_embd] * s_r[k]) * w_norm[k]);
        }
    } else {
        float * dres = (float *) dst + (int64_t) t*hc*n_embd;
        float * dmix = (float *) dst + (int64_t) nt*hc*n_embd + (int64_t) t*n_embd;
        const float * gt = gate + t*sg1;
        for (int k = tid; k < hc*n_embd; k += 256) {
            dres[k] = s_r[k];
        }
        for (int i = tid; i < n_embd; i += 256) {
            float sum = 0.0f;
            for (int h = 0; h < hc; ++h) {
                const float xn = (s_rs[h] * s_r[h*n_embd + i]) * w_norm[h*n_embd + i];
                sum += xn * (1.0f / (1.0f + expf(-gt[h*n_embd + i])));
            }
            dmix[i] = scale * sum;
        }
    }
}

void ggml_cuda_op_fle_hc_pf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * res  = dst->src[0];
    const ggml_tensor * x    = dst->src[1];
    const ggml_tensor * inj  = dst->src[2];
    const ggml_tensor * wn   = dst->src[3];
    const ggml_tensor * gate = dst->src[4];
    const bool is_b = dst->op == GGML_OP_FLE_HC_PF_B;
    const float eps   = ggml_get_op_params_f32(dst, 0);
    const float scale = is_b ? ggml_get_op_params_f32(dst, 1) : 0.0f;
    const int n_embd = (int) res->ne[0];
    const int hc     = (int) res->ne[1];
    const int nt     = (int) res->ne[2];
    const size_t smem = (size_t) hc*n_embd*sizeof(float);
    GGML_ASSERT(hc <= 4 && smem <= 48*1024);
    const dim3 grid(nt, 1, 1);
    const dim3 block(256, 1, 1);
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid, block, smem, ctx.stream());
    auto go = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, lp, (const float *) res->data, (const float *) x->data, (const float *) inj->data,
                (const float *) wn->data, is_b ? (const float *) gate->data : nullptr, dst->data, n_embd, hc, nt,
                (int64_t) (res->nb[2] / sizeof(float)), (int64_t) (x->nb[1] / sizeof(float)),
                (int64_t) (inj->nb[0] / sizeof(float)), (int64_t) (inj->nb[1] / sizeof(float)),
                is_b ? (int64_t) (gate->nb[1] / sizeof(float)) : 0, eps, scale);
    };
    if (is_b) {
        go(fle_hc_pf_f32<true>);
    } else {
        go(fle_hc_pf_f32<false>);
    }
}
