// fle_prompt_attn_pair.cuh - prefill in FLE, stage 3, FLE 2.2: the union attention with two warps a query, and the order of a tile's union.  Included by fle_prompt_attn.cu
// only, inside its anonymous namespace (its constants, UnionTile, RowQ and the MMA wrappers).
//
// union_attn_fq8_pair_kernel: adapted from Basalt src/models/qwen4exp/kernels/qsa_prompt_union_tile.cuh, pull request #4021 (32760cc2, "double warp occupancy in
// union_attn_kernel via split-N/D warp pairs"), which Basalt adapted from NInfer; Apache License, Version 2.0, as fle_prompt_attn.cu.  FLE's changes, all inside the marked section:
//   - FLE's q8_0 cells, V rotation, gate, FP16 rows and int8 image, as in union_attn_fq8_kernel;
//   - the rows and masks of two stages lie side by side (no copy, one barrier a stage less);
//   - a query computes only the groups of 16 keys that hold one of its cells (`each`): a skipped group would have added products with probability zero, so the bits stay;
//     the pair shares out the groups it computes (the first half of them, then the rest: the same order of summation), not the stage;
//   - which warp of a pair takes the first half alternates over the queries: with one group left for a pair, the products spread over the SM's four sub-partitions;
//   - a stage of 64 or 96 keys (N): the wider one passes the block's barriers and the softmax less often and mixes more queries' groups;
//   - OWN: K and V are decoded into two planes, and a warp loads and unpacks four rows of its own.  Its copies then need a warp barrier instead of the block's, and it
//     unpacks as soon as its products are done, beside warps that still compute: two of the block's four barriers a stage go, and with them two idle phases of the
//     tensor cores.  Same order of summation, same bits.
// union_order_kernel (FLE, MIT): the union's blocks in the Gray order of the set of queries that use them, its groups dealt out evenly to the
// stages.  query_sig_kernel, query_rank_kernel (FLE, MIT): queries with similar selections into the same tile.

// ===== BEGIN Apache-2.0 section (NInfer block-union sparse GQA via Basalt qsa_prompt_union_tile.cuh, pull request #4021, adapted for FLE's q8_0 cells) =====
template <int KEYS, bool OWN>
struct UnionSmemP {
    static constexpr int N = KEYS;      // keys a stage: 64 or 96 (24 blocks, one a lane of the mask's ballot)
    static constexpr int NG = N / 16;   // groups of 16 keys: an MMA's M
    union {
        struct {
            alignas(16) uint16_t dec[(OWN ? 2 : 1) * N * 256];   // the decoded FP16 tile: K, then V; OWN: K and V behind it
            alignas(16) uint8_t packed[N * FQ8_HEAD];            // the next q8_0 rows
        } c;
        alignas(16) uint16_t queries[UQ * UHEADS * 256];
    };
    alignas(16) unsigned pf[UQ][NG][32][2];    // packed FP16 probabilities, shared by a query's two warps
    alignas(16) float pair_ts[UQ][32][2];      // the first half's partial row sums (a lane each)
    alignas(16) float pair_m[UQ][2][UHEADS];   // each half's maxima; at the end the inverse sums
    alignas(16) float pair_amax[UQ][2];        // each half's largest |value| (rq)
    int rows[2][N];                            // FLE: this stage's and the next one's, by turns
    unsigned mask[2][N / 4];
};

// MODE 1 / 2 and the epilogue: union_attn_fq8_kernel's.  PACK16: expand_blocks in place of 8 FP32 conversions a thread (the same bits)
template <int MODE, bool PACK16, int KEYS, bool OWN>
__global__ void __launch_bounds__(512, 1)
    union_attn_fq8_pair_kernel(const uint16_t* __restrict__ q, const uint8_t* __restrict__ kbase, const uint8_t* __restrict__ vbase, long long row_bytes,
                               const UnionTile* __restrict__ tiles, int n_q, int n_kv_heads, const void* __restrict__ q_full, uint16_t* out16, int vrot, int each,
                               RowQ rq, const int* __restrict__ perm) {
    using S = UnionSmemP<KEYS, OWN>;
    constexpr int N = S::N, NG = S::NG, NH = NG / 2;   // NH: at most as many groups a half
    static_assert(N == 64 || N == 96);
    static_assert(!OWN || (N == 64 && PACK16));   // expand_blocks gives a warp the 32 blocks of rows 4 w .. 4 w + 3
    static_assert(sizeof(S) <= 96 * 1024);        // of the 100 KiB of shared memory a Blackwell SM has
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int qidx = warp >> 1, half = (warp & 1) ^ ((warp >> 2) & 1);
    // FLE: the query in a tile's slot: by position, or (perm) as query_rank_kernel has put them together; n_q: none
    const auto query = [&](int slot) {
        const int i = group * UQ + slot, v = perm != nullptr ? __ldg(perm + i) : i;
        return v >= 0 && v < n_q ? v : n_q;
    };
    const int qi = query(qidx);
    const bool live = qi < n_q && ((tile.live >> qidx) & 1u);
    const int n_head = n_kv_heads * UHEADS;
    const int end = count * 4;

    for (int i = t; i < UQ * UHEADS * 32; i += 512) {
        const int row = i / 32, d = (i % 32) * 8, qq = query(row / UHEADS), h = row % UHEADS;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (qq < n_q) v = __ldg(reinterpret_cast<const uint4*>(q + ((size_t) qq * n_head + head * UHEADS + h) * 256 + d));
        *reinterpret_cast<uint4*>(s.queries + row * 256 + swz(row, d)) = v;
    }
    __syncthreads();
    unsigned qf[16][2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int r = qidx * 8 + (lane & 7), d = k * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * 256 + swz(r, d)));
    }
    __syncthreads();

    // the union's entries of the stage starting at key `start` into buffer p
    auto fetch = [&](int start, int p) {
        if (t < N / 4) {
            const int e = start / 4 + t;
            unsigned m = 0u;
            int id = -1;
            if (e < count) {
                const UnionBlock b = tile.blocks[e];
                id = b.id;
                m = b.membership;
            }
            s.mask[p][t] = m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[p][t * 4 + r] = id >= 0 && ((m >> (8 * r)) & 0xffu) ? id * 4 + r : -1;   // FLE: cell = position
        }
    };
    // FLE: the head's 272 bytes of each row (17 pieces) into the packed slot
    auto stage = [&](bool key, int p) {
        const uint8_t* base = (key ? kbase : vbase) + (size_t) head * FQ8_HEAD;
        if constexpr (OWN) {   // eight lanes a row, two pieces each, the first one also the seventeenth
            const int row = t >> 3, c = lane & 7;
            const long long r = s.rows[p][row];
            uint8_t* dst = s.c.packed + row * FQ8_HEAD + c * 32;
            if (r >= 0) {
                const uint8_t* src = base + r * row_bytes + c * 32;
                cp16(dst, src);
                cp16(dst + 16, src + 16);
                if (c == 0) cp16(dst + 256, src + 256);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(dst + 16) = make_uint4(0, 0, 0, 0);
                if (c == 0) *reinterpret_cast<uint4*>(dst + 256) = make_uint4(0, 0, 0, 0);
            }
        } else {
            for (int i = t; i < N * FQ8_PIECES; i += 512) {
                const int row = i / FQ8_PIECES, c = i % FQ8_PIECES;
                const long long r = s.rows[p][row];
                uint8_t* dst = s.c.packed + row * FQ8_HEAD + c * 16;
                if (r >= 0) cp16(dst, base + r * row_bytes + c * 16);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    };
    // waits for the rows on their way, then unpacks them into the plane at `to`; OWN: when it returns, the warp's packed rows are free for the next ones
    uint16_t* const vplane = s.c.dec + (OWN ? N * 256 : 0);
    auto expand = [&](uint16_t* to) {
        cp_wait0();
        if constexpr (OWN) __syncwarp();   // the copies of the lane's block are its own warp's
        else __syncthreads();
        if constexpr (PACK16) expand_blocks<N, 512>(s.c.packed, to, t);
        else expand_values<N, 512>(s.c.packed, to, t);
        if constexpr (OWN) __syncwarp();
    };

    const unsigned turn = (unsigned) ((lane >> 1) & 3) * 32u;   // what the swizzle of row (lane & 7) does to the bytes of 16 values

    float acc[8][4];   // values half * 128 ... of the query's eight heads
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)

    if (end > 0) {
        fetch(0, 0);
        __syncthreads();
        stage(true, 0);
        cp_commit();
        fetch(N, 1);
    }
    for (int start = 0, p = 0; start < end; start += N, p ^= 1) {
        expand(s.c.dec);
        if constexpr (!OWN) __syncthreads();
        stage(false, p);   // OWN: over the packed rows this warp has just unpacked
        cp_commit();
        if constexpr (OWN) __syncthreads();   // K decoded; every warp is through with the stage before, so V's plane is free
        const unsigned grp = groups_of<NG>(s.mask[p], lane, qidx, each != 0);   // the groups this query computes: the same on both warps
        if (grp) {
            // the pair's groups in ascending order: the first ceil(n / 2) to half 0, the rest to half 1; g[n] < 0: none (g[0] too when half 1 has nothing to do)
            const int first = (__popc(grp) + 1) >> 1;
            unsigned left = grp;
            int g[NH];
#pragma unroll
            for (int n = 0; n < NH; ++n)
                if (half && n < first) left &= left - 1u;
#pragma unroll
            for (int n = 0; n < NH; ++n) {
                g[n] = half || n < first ? __ffs(left) - 1 : -1;
                left &= left - 1u;
            }
            float score[NH][4];
#pragma unroll
            for (int n = 0; n < NH; ++n) score[n][0] = score[n][1] = score[n][2] = score[n][3] = g[n] >= 0 ? 0.0f : -INFINITY;
            // where this lane's part of (group gn, values 16 k ..) lies: row gn * 16 + (lane & 15), value 16 k + 8 (lane >> 4), in swz's order.  The swizzle turns k's lower two
            // bits and the 8 alone, so four addresses do and the rest are constant offsets
            const unsigned krow = saddr(s.c.dec) + (unsigned) (lane & 15) * 512u + (unsigned) (((lane >> 4) ^ lane) & 1) * 16u;
            const auto kat = [&](int gn, int k) { return krow + (unsigned) gn * 8192u + ((unsigned) ((k & 3) * 32) ^ turn) + (unsigned) ((k >> 2) * 128); };
            // every score sums k = 0 .. 15 in order
            if (NH == 2 && g[1] >= 0) {   // k outside, both groups inside
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    unsigned kf[2][4];
                    ldsm_x4(kf[0], kat(g[0], k));
                    ldsm_x4(kf[1], kat(g[1], k));
                    mma(score[0], kf[0], qf[k][0], qf[k][1]);
                    mma(score[1], kf[1], qf[k][0], qf[k][1]);
                }
            } else {   // group by group, the next step's keys loaded ahead
#pragma unroll
                for (int n = 0; n < (NH == 2 ? 1 : NH); ++n) {
                    if (g[n] < 0) continue;
                    unsigned kf[2][4];
                    ldsm_x4(kf[0], kat(g[n], 0));
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        if (k + 1 < 16) ldsm_x4(kf[(k + 1) & 1], kat(g[n], k + 1));
                        mma(score[n], kf[k & 1], qf[k][0], qf[k][1]);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < NH; ++n) {
                if (g[n] < 0) continue;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = g[n] * 16 + gid + (j / 2) * 8;
                    if (!(s.mask[p][r / 4] & (1u << (8 * (r % 4) + qidx)))) score[n][j] = -INFINITY;
                }
            }
            // the online softmax (log2 domain) over both halves, while V is on its way
            float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int n = 0; n < NH; ++n)
#pragma unroll
                for (int j = 0; j < 4; ++j) m[j % 2] = fmaxf(m[j % 2], score[n][j]);
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            if (gid == 0) {
                s.pair_m[qidx][half][lid * 2] = m[0];
                s.pair_m[qidx][half][lid * 2 + 1] = m[1];
            }
            pair_sync(qidx);
            float alpha[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                m[h] = fmaxf(m[h], s.pair_m[qidx][half ^ 1][lid * 2 + h]);
                const float prev = mx[h];
                mx[h] = fmaxf(mx[h], m[h]);
                smx[h] = mx[h] == -INFINITY ? 0.0f : mx[h] * scale;
                alpha[h] = ex2(__fmaf_rn(prev, scale, -smx[h]));
            }
            float pr[NH][4];
#pragma unroll
            for (int n = 0; n < NH; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) pr[n][j] = ex2(__fmaf_rn(score[n][j], scale, -smx[j % 2]));
                if (g[n] < 0) continue;
                const unsigned packed[2] = {pack_h2(pr[n][0], pr[n][1]), pack_h2(pr[n][2], pr[n][3])};
                const int src = lid * 8 + gid / 2;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                    const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                    s.pf[qidx][g[n]][lane][j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
                }
            }
            // the row sums: half 0's part first, half 1 goes on from it (the order of one warp over all groups)
            if (half == 0) {
                float ts[2] = {0.0f, 0.0f};
#pragma unroll
                for (int n = 0; n < NH; ++n)
#pragma unroll
                    for (int j = 0; j < 4; ++j) ts[j % 2] += pr[n][j];
                s.pair_ts[qidx][lane][0] = ts[0];
                s.pair_ts[qidx][lane][1] = ts[1];
            }
            pair_sync(qidx);
            if (half == 1) {
                float ts[2] = {s.pair_ts[qidx][lane][0], s.pair_ts[qidx][lane][1]};
#pragma unroll
                for (int n = 0; n < NH; ++n)
#pragma unroll
                    for (int j = 0; j < 4; ++j) ts[j % 2] += pr[n][j];
                sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
                sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
            }
            if (__any_sync(0xffffffffu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {   // no new maximum: nothing to scale
#pragma unroll
                for (int n = 0; n < 8; ++n)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
            }
        }
        // not OWN: its barrier lets V over K only when every warp has done its scores
        expand(vplane);
        if constexpr (!OWN) __syncthreads();
        if (start + N < end) {
            stage(true, p ^ 1);
            cp_commit();
        }
        if constexpr (OWN) __syncthreads();
        // V decoded; every warp is through with K, this stage's rows and its mask, and has written its probabilities
        if (start + N < end) fetch(start + 2 * N, p);
        if (!grp) continue;
        // the same for (group k, values half * 128 + 16 n ..): row k * 16 + (lane & 7) + 8 (lane >> 4), 8 further for lanes 8 .. 15 and 24 .. 31
        const unsigned vrow = saddr(vplane) + (unsigned) ((lane & 7) + (lane >> 4) * 8) * 512u + (unsigned) half * 256u + (unsigned) (((lane >> 3) ^ lane) & 1) * 16u;
#pragma unroll
        for (int k = 0; k < NG; ++k) {
            if (!((grp >> k) & 1u)) continue;
            const uint2 pu = *reinterpret_cast<const uint2*>(s.pf[qidx][k][lane]);
            const auto vat = [&](int n) { return vrow + (unsigned) k * 8192u + ((unsigned) ((n & 3) * 32) ^ turn) + (unsigned) ((n >> 2) * 128); };
            unsigned vf[2][4];
            ldsm_x4_t(vf[0], vat(0));
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                if (n + 1 < 8) ldsm_x4_t(vf[(n + 1) & 1], vat(n + 1));
                mma(acc[n], vf[n & 1], pu.x, pu.y);
            }
        }
    }
    cp_wait0();
    if (live) {
        float inv[2] = {0.0f, 0.0f};
        if (half == 1) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float l = sum[h];
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
                inv[h] = l > 0.0f ? 1.0f / l : 0.0f;
            }
            if (gid == 0) {
                s.pair_m[qidx][0][lid * 2] = inv[0];
                s.pair_m[qidx][0][lid * 2 + 1] = inv[1];
            }
        }
        pair_sync(qidx);
        if (half == 0) {
            inv[0] = s.pair_m[qidx][0][lid * 2];
            inv[1] = s.pair_m[qidx][0][lid * 2 + 1];
        }
        // FLE: union_attn_fq8_kernel's epilogue over this warp's 128 values.  acc[n][j] is value d = half * 128 + n * 16 + (j >> 1) * 8 + gid of head lid * 2 + (j & 1);
        // the rotation's blocks of 64 values lie within a half (d's bits 0..2 across the lanes, 3..5 in the registers)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= inv[j % 2];
        if (vrot) {
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[n][j] *= 1.0f / 8.0f;
#pragma unroll
            for (int bit = 1; bit < 8; bit <<= 1)
#pragma unroll
                for (int n = 0; n < 8; ++n)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float peer = __shfl_xor_sync(0xffffffffu, acc[n][j], bit << 2);
                        acc[n][j] = (gid & bit) ? __fsub_rn(peer, acc[n][j]) : __fadd_rn(acc[n][j], peer);
                    }
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float a = acc[n][j], b = acc[n][j + 2];
                    acc[n][j] = __fadd_rn(a, b);
                    acc[n][j + 2] = __fsub_rn(a, b);
                }
#pragma unroll
            for (int step = 1; step < 4; step <<= 1)
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    if (n & step) continue;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float a = acc[n][j], b = acc[n + step][j];
                        acc[n][j] = __fadd_rn(a, b);
                        acc[n + step][j] = __fsub_rn(a, b);
                    }
                }
        }
        // an 8 x 8 exchange over the lanes' gid: slot m of block k then holds value (8 k + gid) * 8 + m of this half, eight consecutive values a lane
        const auto slot = [&](int hh, int k, int m) -> float& { return acc[k * 4 + (m >> 1)][((m & 1) << 1) | hh]; };
#pragma unroll
        for (int bit = 4; bit > 0; bit >>= 1) {
            const bool up = (gid & bit) != 0;
#pragma unroll
            for (int k = 0; k < 2; ++k)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh)
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m & bit) continue;
                        float &lo = slot(hh, k, m), &hi = slot(hh, k, m | bit);
                        const float got = __shfl_xor_sync(0xffffffffu, up ? lo : hi, bit << 2);
                        if (up) lo = got;
                        else hi = got;
                    }
        }
        float amax = 0.0f;   // of this half's FP16 values (rq)
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const size_t row = (size_t) qi * n_head + head * UHEADS + lid * 2 + hh;
                const int d0 = half * 128 + (8 * k + gid) * 8;
                float raw[8];
                if constexpr (MODE == 1) {
                    const float4* g = reinterpret_cast<const float4*>(static_cast<const float*>(q_full) + row * 512 + 256 + d0);
                    const float4 a = __ldg(g), b = __ldg(g + 1);
                    raw[0] = a.x; raw[1] = a.y; raw[2] = a.z; raw[3] = a.w; raw[4] = b.x; raw[5] = b.y; raw[6] = b.z; raw[7] = b.w;
                } else {
                    const uint4 w = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q_full) + row * 512 + 256 + d0));
                    const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        raw[2 * i] = __uint_as_float(u[i] << 16);
                        raw[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
                    }
                }
                unsigned o[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) o[i] = pack_h2(gate_fast(slot(hh, k, 2 * i), raw[2 * i]), gate_fast(slot(hh, k, 2 * i + 1), raw[2 * i + 1]));
                *reinterpret_cast<uint4*>(out16 + row * 256 + d0) = make_uint4(o[0], o[1], o[2], o[3]);
                if (rq.codes != nullptr)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&o[i]));
                        amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
                    }
            }
        if (rq.codes != nullptr) {
            amax = basalt::prefill::i8::warp_amax(amax);
            if (lane == 0) s.pair_amax[qidx][half] = amax;
            pair_sync(qidx);
            if (lane == 0 && half == 0) rq.pamax[(size_t) qi * n_kv_heads + head] = fmaxf(amax, s.pair_amax[qidx][1]);
        }
    }
    if (rq.codes != nullptr && rowq_last(rq, group, n_kv_heads) && live) rowq_emit(rq, out16, qi, n_kv_heads, half * 32 + lane, 64);
}
// ===== END Apache-2.0 section =====

// FLE (MIT): the blocks of a tile's union in another order.  The union lists them by position; the queries that share a block are then spread over all stages and few
// stages or groups of 16 keys are free of a query.  Sorted by the set of queries that use a block (its cells' membership bytes together), in Gray order (neighbouring
// sets differ by one query), blocks of the same set come in a row, a set's blocks still by position: a stable counting sort, so a run repeats its bits.  Only the order
// of summation changes.  Sorting by the number of queries alone would win nothing: a stage of blocks with one user each still has blocks of all eight queries.
// deal: a stage takes as long as the fullest of the SM's four sub-partitions, and the two warps of an even query sit in two of them, those of an odd one in the other two
// (assumed: warp number modulo 4).  Neighbours in the Gray order load the same queries, so the full groups of four blocks are sorted once more, by how many more even than
// odd queries use them, and every stage gets two from either end.  The last blocks (fewer than four) stay at the end.
struct OrderSmem {
    UnionBlock in[UCAP];
    unsigned at[8][256];   // [warp][key]: how many of the warp's items have the key, then where its next one goes
    unsigned wsum[8];
};
__host__ __device__ __forceinline__ unsigned query_set(unsigned membership) {
    membership |= membership >> 16;
    return (membership | (membership >> 8)) & 0xffu;
}
__host__ __device__ __forceinline__ unsigned gray_rank(unsigned membership) {
    unsigned m = query_set(membership);
    m ^= m >> 1;
    m ^= m >> 2;
    return m ^ (m >> 4);
}
// a stable counting sort of n items by key(i) < 256, 256 threads: put(i, r) for every item, r its place
template <class Key, class Put>
__device__ __forceinline__ void stable_sort_256(OrderSmem& s, int n, const Key& key, const Put& put) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int per = (n + 7) / 8, a = w * per, b = min(n, a + per);   // the warp's items
#pragma unroll
    for (int i = 0; i < 8; ++i) s.at[i][t] = 0u;
    __syncthreads();
    for (int i = a + lane; i < b; i += 32) atomicAdd(&s.at[w][key(i)], 1u);
    __syncthreads();
    // thread t: key t.  Its items start behind all smaller keys', warp by warp
    unsigned c[8], mine = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        c[i] = mine;
        mine += s.at[i][t];
    }
    unsigned inc = mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) s.wsum[w] = inc;
    __syncthreads();
    unsigned base = inc - mine;
#pragma unroll
    for (int i = 0; i < 8; ++i) base += i < w ? s.wsum[i] : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) s.at[i][t] = base + c[i];
    __syncthreads();
    for (int i0 = a; i0 < b; i0 += 32) {
        const int i = i0 + lane;
        const bool on = i < b;
        const unsigned k = on ? key(i) : 256u;
        const unsigned same = __match_any_sync(0xffffffffu, k);
        const unsigned r = on ? s.at[w][k] + __popc(same & ((1u << lane) - 1u)) : 0u;
        __syncwarp();
        if (on) {
            put(i, (int) r);
            if (31 - __clz(same) == lane) s.at[w][k] = r + 1u;   // the last lane with the key
        }
        __syncwarp();
    }
    __syncthreads();
}
__host__ __device__ __forceinline__ int even_less_odd(unsigned set) {   // 0 .. 8
#ifdef __CUDA_ARCH__
    return 4 + __popc(set & 0x55u) - __popc(set & 0xaau);
#else
    return 4 + __builtin_popcount(set & 0x55u) - __builtin_popcount(set & 0xaau);
#endif
}
__host__ __device__ __forceinline__ int dealt_place(int r, int full) { return 2 * r < full ? 2 * r : 2 * (full - 1 - r) + 1; }   // of the r-th of `full` groups
__global__ void __launch_bounds__(256) union_order_kernel(UnionTile* tiles, int deal) {
    __shared__ OrderSmem s;
    UnionTile& tile = tiles[blockIdx.x];
    const int n = tile.count, t = threadIdx.x;
    if (n <= 4) return;   // one group, or UFALLBACK
    for (int i = t; i < n; i += 256) s.in[i] = tile.blocks[i];
    stable_sort_256(s, n, [&](int i) { return gray_rank(s.in[i].membership); }, [&](int i, int r) { tile.blocks[r] = s.in[i]; });
    const int full = n / 4;
    if (!deal || full <= 4) return;
    for (int i = t; i < n; i += 256) s.in[i] = tile.blocks[i];
    stable_sort_256(
        s, full,
        [&](int g) {
            const UnionBlock* b = s.in + g * 4;
            return (unsigned) even_less_odd(query_set(b[0].membership | b[1].membership | b[2].membership | b[3].membership));
        },
        [&](int g, int r) {
            const int to = dealt_place(r, full);
#pragma unroll
            for (int i = 0; i < 4; ++i) tile.blocks[to * 4 + i] = s.in[g * 4 + i];
        });
}

// FLE (MIT): queries with similar selections into one tile: the union of eight neighbours holds every block one of them selects, and each is loaded, unpacked and passed
// by all.  A query's signature is four min-hashes of its blocks, a byte each: two queries share a byte about as often as their selections overlap (blocks in common over
// blocks in all), and by chance once in 256.  Sorted by the signature, then by position, eight at a time make a tile.  Only the order of summation changes, for a query's
// own cells are the same in every tile.
constexpr int SIGS = 4;
__host__ __device__ __forceinline__ unsigned sig_hash(int block, int f) {
    const unsigned x = ((unsigned) block + 1u) * (f == 0 ? 2654435761u : f == 1 ? 3266489917u : f == 2 ? 668265263u : 374761393u);
    return x ^ (x >> 15);
}
__global__ void __launch_bounds__(256) query_sig_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int n_q, int cap, unsigned* __restrict__ sig) {
    const int lane = threadIdx.x & 31, q = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (q >= ((n_q + 3) & ~3)) return;
    const int n = q < n_q ? __ldg(steps + (size_t) q * kStepCount + kStepWidth) : 0;
    const int32_t* my = ids + (size_t) q * cap;
    unsigned lo[SIGS];
#pragma unroll
    for (int f = 0; f < SIGS; ++f) lo[f] = 0xffffffffu;
    for (int i = lane; i < n; i += 32) {
        const int b = __ldg(my + i) >> 2;
#pragma unroll
        for (int f = 0; f < SIGS; ++f) lo[f] = min(lo[f], sig_hash(b, f));
    }
    unsigned v = 0u;
#pragma unroll
    for (int f = 0; f < SIGS; ++f) {
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) lo[f] = min(lo[f], __shfl_xor_sync(0xffffffffu, lo[f], o));
        v = (v << 8) | (lo[f] & 0xffu);
    }
    if (lane == 0) sig[q] = v;   // behind the last query, up to a multiple of 4: 0xffffffff
}
// thread i: query i's place among all n_q by (signature, position), counted: a stable sort in one launch.  Slots behind the last query: -1
__global__ void __launch_bounds__(256) query_rank_kernel(const unsigned* __restrict__ sig, int n_q, int slots, int* __restrict__ perm) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint4* keys = reinterpret_cast<uint4*>(smem_raw);
    const int n4 = (n_q + 3) / 4, me = blockIdx.x * 256 + threadIdx.x;
    for (int i = threadIdx.x; i < n4; i += 256) keys[i] = __ldg(reinterpret_cast<const uint4*>(sig) + i);
    __syncthreads();
    if (me >= n_q) {
        if (me < slots) perm[me] = -1;
        return;
    }
    const unsigned key = reinterpret_cast<const unsigned*>(keys)[me];
    int at = 0;
    for (int i = 0; i < n4; ++i) {
        const uint4 k = keys[i];
        const int j = i * 4;
        at += (k.x < key || (k.x == key && j < me)) + (k.y < key || (k.y == key && j + 1 < me)) + (k.z < key || (k.z == key && j + 2 < me)) +
              (k.w < key || (k.w == key && j + 3 < me));
    }
    perm[at] = me;
}
