// test-fle-basalt-fp4-kq.inc - FLE code (MIT like the rest of FLE), included once by test-fle-basalt-fp4.cpp inside its anonymous namespace: the prompt's Q4_K / Q5_K
// experts on the FP4 tensor cores (src/prefill/moe_fp4_tma_kq.cuh) over synthetic K-quant experts.
//   - the split of every 32 values into two E2M1 terms again on the CPU, with the kernel's FP16 steps; H and the down rows against exact (double) products of
//     those terms with the activation planes the GPU wrote, for Q4_K and Q5_K gate/up and down, with three and with four products;
//   - rows in other blocks and beside other neighbours give the same bits, a zero token gives zero rows, nothing is written past the last row;
//   - the same layer through today's int8 kernels (moe_fused_iq.cu): what either path is off the exact K-quant products (printed, no limit).
//   test-fle-basalt-fp4 --kq         only this part        test-fle-basalt-fp4 --kq-bench    us a layer against today's int8 kernels
namespace fu = basalt::prefill::fused;

double h16(double v) {   // to the nearest FP16 number, ties to even (finite values inside the range)
    if (v == 0.0) return 0.0;
    const double ulp = std::ldexp(1.0, std::max(std::ilogb(v), -14) - 10);
    return std::nearbyint(v / ulp) * ulp;
}
float half_value(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return basalt::kernels::f32_from_f16(h);
}

// Three stacked tensors of random super-blocks: d and dmin over the range of real experts and somewhat beyond, some of them 0, scales and mins 0 .. 63, every code
struct KqExperts {
    int gu = 0, dn = 0;
    std::vector<uint8_t> gate, up, down;
    size_t gr() const { return fp4::kq_row_bytes(gu, N); }
    size_t dr() const { return fp4::kq_row_bytes(dn, FF); }
};
KqExperts make_kq(int gu, int dn, uint32_t seed) {
    KqExperts x;
    x.gu = gu;
    x.dn = dn;
    x.gate.resize((size_t) E * FF * x.gr());
    x.up.resize((size_t) E * FF * x.gr());
    x.down.resize((size_t) E * N * x.dr());
    parallel(E, [&](int e) {
        std::mt19937 rng(seed + (uint32_t) e);
        std::uniform_real_distribution<float> ex(-13.5f, -10.5f);
        const auto fill = [&](uint8_t* p, size_t bytes, int type) {
            const size_t sb = type == fp4::kKqQ5 ? 176 : 144;
            for (size_t o = 0; o < bytes; o += 4) {
                const uint32_t v = (uint32_t) rng();
                std::memcpy(p + o, &v, 4);
            }
            for (size_t o = 0; o < bytes; o += sb) {
                const uint32_t kind = rng() % 64u;
                const uint16_t h[2] = {basalt::kernels::f16_from_f32(kind == 0 || kind == 2 ? 0.0f : std::exp2(ex(rng))),
                                       basalt::kernels::f16_from_f32(kind == 1 || kind == 2 ? 0.0f : 8.0f * std::exp2(ex(rng)))};
                std::memcpy(p + o, h, 4);
                if (kind == 3) std::memset(p + o + 4, 0, 12);   // every scale and min 0
            }
        };
        fill(x.gate.data() + (size_t) e * FF * x.gr(), FF * x.gr(), gu);
        fill(x.up.data() + (size_t) e * FF * x.gr(), FF * x.gr(), gu);
        fill(x.down.data() + (size_t) e * N * x.dr(), N * x.dr(), dn);
    });
    return x;
}
struct DevKq {
    Dev gate, up, down;
    explicit DevKq(const KqExperts& x) : gate(x.gate.size()), up(x.up.size()), down(x.down.size()) { ::up(gate, x.gate); ::up(up, x.up); ::up(down, x.down); }
};

// A row of n values: ggml's own values w, and the kernel's two terms t1 and t2, all in weights (not in the kernel's unit)
void kq_row(const uint8_t* p, int type, int n, float* w, float* t1, float* t2) {
    const bool q5 = type == fp4::kKqQ5;
    const double unit = fp4::kKqUnit, sixth = h16(1.0 / 6.0);
    for (int b = 0; b < n / 256; ++b, p += q5 ? 176 : 144) {
        const float d = half_value(p), dm = half_value(p + 2);
        const uint8_t *s = p + 4, *qh = p + 16, *qs = p + (q5 ? 48 : 16);
        for (int ib = 0; ib < 8; ++ib) {
            const int sc = ib < 4 ? s[ib] & 63 : (s[ib + 4] & 15) | (s[ib - 4] >> 6) << 4, mn = ib < 4 ? s[ib + 4] & 63 : (s[ib + 4] >> 4) | (s[ib] >> 6) << 4;
            const float a = d * (float) sc / fp4::kKqUnit, m = -dm * (float) mn / fp4::kKqUnit;
            const float s1 = e4m3_value(e4m3_code(std::max(std::fabs(m), std::fabs(std::fma(a, q5 ? 31.0f : 15.0f, m))) * (1.0f / 6.0f)));
            const float inv = 1.0f / std::max(s1, 0x1p-9f);
            const double A = h16(a * inv), B = h16(m * inv);
            for (int g = 0; g < 2; ++g) {   // 16 values under one second scale
                double r[16], top = 0;
                float *ow = w + 256 * b + 32 * ib + 16 * g, *o1 = t1 + 256 * b + 32 * ib + 16 * g, *o2 = t2 + 256 * b + 32 * ib + 16 * g;
                for (int j = 0; j < 16; ++j) {
                    const int l = 16 * g + j, q = (qs[32 * (ib / 2) + l] >> (ib % 2 ? 4 : 0) & 15) | (q5 ? (qh[l] >> ib & 1) << 4 : 0);
                    const double y = h16(q * A + B), v = e2m1_value(e2m1_code((float) y));
                    r[j] = y - v;
                    top = std::max(top, std::fabs(r[j]));
                    ow[j] = (float) (((double) a * q + m) * unit);
                    o1[j] = (float) (v * s1 * unit);
                }
                const float s2 = e4m3_value(e4m3_code((float) h16(top * h16(s1 * sixth))));
                const double rho = s2 > 0.0f ? h16(s1 * (1.0f / s2)) : 0.0;
                for (int j = 0; j < 16; ++j) o2[j] = (float) (e2m1_value(e2m1_code((float) h16(r[j] * rho))) * s2 * unit);
            }
        }
    }
}

fp4::StackedKq kq_tensors(const KqExperts& X, const DevKq& w, int products) {
    fp4::StackedKq b;
    b.n = E;
    b.gate = w.gate.as<uint8_t>(); b.up = w.up.as<uint8_t>(); b.down = w.down.as<uint8_t>();
    b.g_stride = b.u_stride = (size_t) FF * X.gr(); b.d_stride = (size_t) N * X.dr();
    b.gu_type = X.gu; b.d_type = X.dn;
    b.n_embd = N; b.ff = FF;
    b.two_x = b.two_h = true;
    b.products = products;
    return b;
}
// run_layer for K-quant experts
Run run_kq_layer(const Routing& R, const Dev& x, const KqExperts& X, const DevKq& w, bool bf16, int products) {
    const int64_t rows = R.rows();
    const size_t osz = bf16 ? 2 : 4;
    Dev bounds(((size_t) E + 1) * 4), ids((size_t) rows * 4), a4x(fp4::token_bytes(R.T, 2 * N)), gsx((size_t) R.T * 4), tile_off(((size_t) E + 1) * 4), blk_off(((size_t) E + 1) * 4),
        blk_gate(((size_t) E + 1) * 4), h((size_t) (rows + GUARD) * FF * 2), a4h(fp4::a4_bytes(rows, 2 * FF, E)), gsh(fp4::scale_count(rows, E) * 4), out((size_t) (rows + GUARD) * N * osz);
    up(bounds, R.bounds);
    up(ids, R.ids);
    ck(cudaMemset(h.p, 0xA5, (size_t) (rows + GUARD) * FF * 2), "memset h");
    ck(cudaMemset(out.p, 0xA5, (size_t) (rows + GUARD) * N * osz), "memset out");
    ck(cudaDeviceSynchronize(), "memset");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    fp4::quantize_tokens(x.as<float>(), R.T, N, N, a4x.p, gsx.as<float>(), s, true);
    fp4::plan_blocks(bounds.as<int32_t>(), E, tile_off.as<int32_t>(), blk_off.as<int32_t>(), s, blk_gate.as<int32_t>());
    fp4::StackedKq b = kq_tensors(X, w, products);
    b.bounds = bounds.as<int32_t>(); b.tile_off = tile_off.as<int32_t>(); b.blk_off = blk_off.as<int32_t>(); b.blk_gate = blk_gate.as<int32_t>();
    b.ids = ids.as<int32_t>();
    b.a4x = a4x.p; b.gsx = gsx.as<float>();
    b.tokens = R.T; b.total_rows = rows;
    b.h_bf16 = h.as<uint16_t>(); b.a4h = a4h.p; b.gsh = gsh.as<float>();
    if (bf16) b.dm16 = out.as<uint16_t>(); else b.dm = out.as<float>();
    fp4::run_kq(b, s);
    ck(cudaStreamSynchronize(s), "K-quant layer");
    ck(cudaStreamDestroy(s), "stream");
    Run r;
    r.tx = r.th = 2;
    r.tile_off = down<int32_t>(tile_off, (size_t) E + 1);
    r.blk_off = down<int32_t>(blk_off, (size_t) E + 1);
    r.blk_gate = down<int32_t>(blk_gate, (size_t) E + 1);
    r.a4x = down<uint8_t>(a4x, fp4::token_bytes(R.T, 2 * N));
    r.a4h = down<uint8_t>(a4h, fp4::a4_bytes(rows, 2 * FF, E));
    r.gsx = down<float>(gsx, (size_t) R.T);
    r.gsh = down<float>(gsh, fp4::scale_count(rows, E));
    r.h = down<uint16_t>(h, (size_t) (rows + GUARD) * FF);
    for (size_t i = (size_t) rows * FF; i < r.h.size(); ++i) r.guard_ok = r.guard_ok && r.h[i] == 0xA5A5u;
    r.h.resize((size_t) rows * FF);
    std::vector<uint8_t> o = down<uint8_t>(out, (size_t) (rows + GUARD) * N * osz);
    for (size_t i = (size_t) rows * N * osz; i < o.size(); ++i) r.guard_ok = r.guard_ok && o[i] == 0xA5u;
    if (bf16) { r.out16.resize((size_t) rows * N); std::memcpy(r.out16.data(), o.data(), r.out16.size() * 2); }
    else { r.out32.resize((size_t) rows * N); std::memcpy(r.out32.data(), o.data(), r.out32.size() * 4); }
    return r;
}

// H and the down rows on the CPU: exact products of the split with the GPU's activation planes; on every row or on sampled ones
void check_kq_products(const char* name, const Routing& R, const std::vector<A4>& tok, const KqExperts& X, const Run& r, int products, bool sample) {
    std::atomic<int64_t> checked{0}, bad{0};
    std::mutex mu;
    double worst_h = 0, worst_d = 0, w2 = 0, e1 = 0, e2 = 0;
    parallel(E, [&](int e) {
        const int32_t r0 = R.bounds[(size_t) e], r1 = R.bounds[(size_t) e + 1];
        if (r1 == r0) return;
        const size_t G = (size_t) 2 * FF * N, D = (size_t) N * FF;
        std::vector<float> w(std::max(G, D)), g1(G), g2(G), d1(D), d2(D);
        double sw = 0, s1 = 0, s2 = 0;
        const auto errors = [&](const std::vector<float>& a, const std::vector<float>& b, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                const double v = w[i], x = v - a[i], y = x - b[i];
                sw += v * v; s1 += x * x; s2 += y * y;
            }
        };
        for (int o = 0; o < 2 * FF; ++o)
            kq_row((o < FF ? X.gate : X.up).data() + ((size_t) e * FF + (size_t) (o % FF)) * X.gr(), X.gu, N, w.data() + (size_t) o * N, g1.data() + (size_t) o * N, g2.data() + (size_t) o * N);
        errors(g1, g2, G);
        for (int o = 0; o < N; ++o)
            kq_row(X.down.data() + ((size_t) e * N + (size_t) o) * X.dr(), X.dn, FF, w.data() + (size_t) o * FF, d1.data() + (size_t) o * FF, d2.data() + (size_t) o * FF);
        errors(d1, d2, D);
        double wh = 0, wd = 0;
        std::vector<double> ref((size_t) std::max(N, FF));
        for (int32_t row = r0; row < r1; ++row) {
            if (sample && row != r0 && row != r1 - 1 && row % 97 != 0) continue;
            ++checked;
            const A4& t = tok[(size_t) R.ids[(size_t) row]];
            const std::vector<float>& q2 = products == 4 ? t.q : t.q1;   // what the second weight term is multiplied by
            const uint16_t* h = r.h.data() + (size_t) row * FF;
            double hmax = 0;
            for (int f = 0; f < FF; ++f) {
                double ag = 0, au = 0;
                for (int k = 0; k < N; ++k) {
                    const size_t i = (size_t) f * N + (size_t) k, u = i + (size_t) FF * N;
                    ag += (double) g1[i] * t.q[(size_t) k] + (double) g2[i] * q2[(size_t) k];
                    au += (double) g1[u] * t.q[(size_t) k] + (double) g2[u] * q2[(size_t) k];
                }
                ag *= t.g;
                au *= t.g;
                ref[(size_t) f] = au * ag / (1.0 + std::exp(-ag));
                hmax = std::max(hmax, std::fabs(ref[(size_t) f]));
            }
            bool ok = true;
            for (int f = 0; f < FF; ++f) {
                const double d = std::fabs((double) bf16(h[f]) - ref[(size_t) f]);
                ok = ok && std::isfinite(bf16(h[f])) && d <= (0.00390625 + 1e-5) * std::fabs(ref[(size_t) f]) + 1e-3 * hmax;
                if (hmax > 0) wh = std::max(wh, d / hmax);
            }
            if (!ok && bad.fetch_add(1) == 0) fail(std::string(name) + ": H row " + std::to_string(row) + " (expert " + std::to_string(e) + ") off its reference");
            const size_t pos = (size_t) r.tile_off[(size_t) e] * fp4::kTileTokens + (size_t) (row - r0);
            const std::vector<float> hq = tile_values(r.a4h.data(), pos, 2), hq1 = tile_values(r.a4h.data(), pos, 2, 1);
            const std::vector<float>& h2 = products == 4 ? hq : hq1;
            const double g = r.gsh[pos];
            double dmax = 0;
            for (int n = 0; n < N; ++n) {
                double a = 0;
                for (int f = 0; f < FF; ++f) a += (double) d1[(size_t) n * FF + (size_t) f] * hq[(size_t) f] + (double) d2[(size_t) n * FF + (size_t) f] * h2[(size_t) f];
                ref[(size_t) n] = a * g;
                dmax = std::max(dmax, std::fabs(ref[(size_t) n]));
            }
            ok = true;
            for (int n = 0; n < N; ++n) {
                const double v = r.out16.empty() ? (double) r.out32[(size_t) row * N + (size_t) n] : (double) bf16(r.out16[(size_t) row * N + (size_t) n]);
                const double d = std::fabs(v - ref[(size_t) n]);
                ok = ok && std::isfinite(v) && d <= (r.out16.empty() ? 0.0 : (0.00390625 + 1e-5) * std::fabs(ref[(size_t) n])) + 1e-3 * dmax;
                if (dmax > 0) wd = std::max(wd, d / dmax);
            }
            if (!ok && bad.fetch_add(1) == 0) fail(std::string(name) + ": output row " + std::to_string(row) + " (expert " + std::to_string(e) + ") off its reference");
        }
        std::lock_guard<std::mutex> lk(mu);
        worst_h = std::max(worst_h, wh);
        worst_d = std::max(worst_d, wd);
        w2 += sw; e1 += s1; e2 += s2;
    });
    std::printf("  %s: %lld rows against exact products of the split: H worst |d| / row max %.2e, output %.2e; split: one term %.2f %%, two %.3f %% off the K-quant -> %s\n", name,
                (long long) checked.load(), worst_h, worst_d, 100 * std::sqrt(e1 / std::max(w2, 1e-300)), 100 * std::sqrt(e2 / std::max(w2, 1e-300)), bad.load() ? "FAIL" : "ok");
}

// One layer through the chain's own steps (fused::group from the router's ids): products 0 = today's int8 kernels on FP32 rows, 3 / 4 = the FP4 kernels.  Returns us a
// layer over `reps` runs; with `off` (reps 0) the relative RMS error of H and of the output against exact products of ggml's values, sampled rows
struct KqError { double h = 0, d = 0; };
float run_kq_path(int T, const std::vector<int32_t>& route, const std::vector<float>& xh, const Dev& x, const KqExperts& X, const DevKq& w, int products, int reps, KqError* off) {
    const int64_t R = (int64_t) T * TOPK;
    Dev ids((size_t) R * 4), scratch(fu::group_bytes(R, E)), slot((size_t) R * 4), src((size_t) R * 4), out((size_t) R * N * 2);
    Dev xa(products ? fp4::token_bytes(T, 2 * N) : fu::act_bytes(T, N)), ha(products ? fp4::a4_bytes(R, 2 * FF, E) : fu::act_bytes(R, FF));
    Dev gsx((size_t) T * 4), plan((size_t) 3 * (E + 1) * 4), h(products ? (size_t) R * FF * 2 : 16), gsh(fp4::scale_count(R, E) * 4);
    up(ids, route);
    ck(cudaDeviceSynchronize(), "upload");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    const int32_t* bounds = scratch.as<int32_t>() + E;
    const auto layer = [&] {
        if (products == 0) fu::quantize_act_native(x.as<float>(), T, N, xa.p, s);
        else fp4::quantize_tokens(x.as<float>(), T, N, N, xa.p, gsx.as<float>(), s, true);
        fu::group(ids.as<int32_t>(), R, TOPK, E, scratch.p, slot.as<int32_t>(), src.as<int32_t>(), s);
        if (products == 0) {
            fu::Batch b;
            b.e0 = 0; b.e1 = E;
            b.gbase = w.gate.as<uint8_t>(); b.dbase = w.down.as<uint8_t>();
            b.gstride = (size_t) FF * X.gr(); b.dstride = (size_t) N * X.dr();
            fu::NativeGeom g;
            g.gu_type = g.up_type = X.gu; g.d_type = X.dn;
            g.gu_row = g.up_row = X.gr(); g.d_row = X.dr();
            g.up_off = (int64_t) ((intptr_t) w.up.p - (intptr_t) w.gate.p);
            g.n_embd = N; g.n_ff = FF;
            g.d16 = true;
            fu::experts_native(b, g, E, R, scratch.p, xa.p, src.as<int32_t>(), ha.p, out.as<float>(), s);
            return;
        }
        int32_t* const p = plan.as<int32_t>();
        fp4::plan_blocks(bounds, E, p, p + (E + 1), s, p + 2 * (E + 1));
        fp4::StackedKq b = kq_tensors(X, w, products);
        b.bounds = bounds; b.tile_off = p; b.blk_off = p + (E + 1); b.blk_gate = p + 2 * (E + 1);
        b.ids = src.as<int32_t>();
        b.a4x = xa.p; b.gsx = gsx.as<float>();
        b.tokens = T; b.total_rows = R;
        b.h_bf16 = h.as<uint16_t>(); b.a4h = ha.p; b.gsh = gsh.as<float>();
        b.dm16 = out.as<uint16_t>();
        fp4::run_kq(b, s);
    };
    layer();
    ck(cudaStreamSynchronize(s), "K-quant path");
    float us = 0.0f;
    if (reps > 0) {
        for (int i = 0; i < 2; ++i) layer();
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        ck(cudaEventRecord(e0, s), "record");
        for (int i = 0; i < reps; ++i) layer();
        ck(cudaEventRecord(e1, s), "record");
        ck(cudaEventSynchronize(e1), "timed layers");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        us = 1e3f * ms / (float) reps;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    ck(cudaStreamDestroy(s), "stream");
    if (off == nullptr) return us;
    const std::vector<int32_t> bd = down<int32_t>(scratch, (size_t) 2 * E + 1), tk = down<int32_t>(src, (size_t) R);
    const std::vector<uint16_t> o = down<uint16_t>(out, (size_t) R * N);
    std::mutex mu;
    double e2 = 0, q2 = 0;
    parallel(E, [&](int e) {
        const int32_t r0 = bd[(size_t) (E + e)], r1 = bd[(size_t) (E + e) + 1];
        if (r1 == r0) return;
        std::vector<float> wg((size_t) 2 * FF * N), wd((size_t) N * FF), a((size_t) N), b((size_t) N);
        for (int i = 0; i < 2 * FF; ++i) kq_row((i < FF ? X.gate : X.up).data() + ((size_t) e * FF + (size_t) (i % FF)) * X.gr(), X.gu, N, wg.data() + (size_t) i * N, a.data(), b.data());
        for (int i = 0; i < N; ++i) kq_row(X.down.data() + ((size_t) e * N + (size_t) i) * X.dr(), X.dn, FF, wd.data() + (size_t) i * FF, a.data(), b.data());
        double x2 = 0, y2 = 0;
        std::vector<double> hv((size_t) FF);
        for (int32_t row = r0; row < r1; row += 61) {
            const float* xr = xh.data() + (size_t) tk[(size_t) row] * N;
            for (int f = 0; f < FF; ++f) {
                double g = 0, u = 0;
                for (int k = 0; k < N; ++k) {
                    g += (double) wg[(size_t) f * N + (size_t) k] * xr[k];
                    u += (double) wg[(size_t) (FF + f) * N + (size_t) k] * xr[k];
                }
                hv[(size_t) f] = u * g / (1.0 + std::exp(-g));
            }
            for (int n = 0; n < N; ++n) {
                double v = 0;
                for (int f = 0; f < FF; ++f) v += (double) wd[(size_t) n * FF + (size_t) f] * hv[(size_t) f];
                const double d = (double) bf16(o[(size_t) row * N + (size_t) n]) - v;
                x2 += d * d;
                y2 += v * v;
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        e2 += x2;
        q2 += y2;
    });
    off->d = std::sqrt(e2 / std::max(q2, 1e-300));
    return us;
}
// the router's form of a routing whose tokens have TOPK experts each
std::vector<int32_t> by_token(const Routing& R) {
    std::vector<int32_t> at((size_t) R.T, 0), ids((size_t) R.T * TOPK, 0);
    for (int e = 0; e < E; ++e)
        for (int32_t row = R.bounds[(size_t) e]; row < R.bounds[(size_t) e + 1]; ++row) {
            const size_t t = (size_t) R.ids[(size_t) row];
            ids[t * TOPK + (size_t) at[t]++] = e;
        }
    return ids;
}

constexpr struct { int gu, dn; const char* name; } kKqPairs[] = {{fp4::kKqQ4, fp4::kKqQ5, "Q4_K gate/up, Q5_K down"}, {fp4::kKqQ5, fp4::kKqQ5, "Q5_K"}, {fp4::kKqQ4, fp4::kKqQ4, "Q4_K"}};

void check_kq(std::mt19937& rng) {
    const int TE = 1200, TR = 4096;
    const std::vector<float> xe = make_tokens(TE, rng);
    Dev dxe(xe.size() * 4);
    up(dxe, xe);
    const auto lists = edge_lists(TE, rng);
    const Routing ea = from_lists(TE, lists), eb = from_lists(TE, moved(lists));
    for (const auto& k : kKqPairs) {
        std::printf("K-quant experts, %s\n", k.name);
        const KqExperts X = make_kq(k.gu, k.dn, 23);
        const DevKq dX(X);
        for (const int products : {3, 4}) {
            const std::string n = std::string("kq edges, ") + std::to_string(products) + " products";
            const Run a = run_kq_layer(ea, dxe, X, dX, true, products), a32 = run_kq_layer(ea, dxe, X, dX, false, products);
            const std::vector<A4> te = check_tokens(n.c_str(), ea, xe, a);
            if (std::memcmp(a.h.data(), a32.h.data(), a.h.size() * 2) != 0) fail(n + ": H differs between the BF16 and FP32 output runs");
            for (size_t i = 0; i < a.out16.size(); ++i)
                if (to_bf16(a32.out32[i]) != a.out16[i]) { fail(n + ": BF16 output row " + std::to_string(i / N) + " is not the FP32 row rounded"); break; }
            check_kq_products(n.c_str(), ea, te, X, a, products, products == 4);
            check_zero_and_guard(n.c_str(), ea, a);
            check_moved(ea, a, eb, run_kq_layer(eb, dxe, X, dX, true, products));
            print_hash(n.c_str(), a);
        }
        const Routing read = read_routing(TR, rng);
        std::vector<float> xr((size_t) TR * N);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : xr) v = nd(rng);
        Dev dxr(xr.size() * 4);
        up(dxr, xr);
        const std::vector<int32_t> route = by_token(read);
        for (const int products : {0, 3, 4}) {
            KqError off;
            (void) run_kq_path(TR, route, xr, dxr, X, dX, products, 0, &off);
            if (!(off.d < 0.1)) fail(std::string("kq path with ") + std::to_string(products) + " products is off by " + std::to_string(off.d));
            std::printf("  kq read, %d tokens, %s: output %.3f %% off the exact products of ggml's values and the FP32 rows (relative RMS)\n", TR,
                        products == 0 ? "int8 kernels" : products == 3 ? "FP4, three products" : "FP4, four products", 100 * off.d);
        }
    }
}

void bench_kq(std::mt19937& rng) {
    for (const auto& k : kKqPairs) {
        const KqExperts X = make_kq(k.gu, k.dn, 23);
        const DevKq dX(X);
        for (const int T : {1024, 4096, 8256}) {
            const std::vector<int32_t> route = by_token(read_routing(T, rng));
            const std::vector<float> x = make_tokens(T, rng);
            Dev dx(x.size() * 4);
            up(dx, x);
            float us[5] = {};
            for (const int products : {0, 1, 3, 4, 4, 3, 1, 0}) us[products] += 0.5f * run_kq_path(T, route, x, dx, X, dX, products, 20, nullptr);
            for (const int products : {0, 1, 3, 4})
                std::printf("bench: kq %s, %d tokens x top %d, %s: %.1f us a layer, %.2f ms per 1000 tokens over 40 layers, %.2f x int8\n", k.name, T, TOPK,
                            products == 0 ? "today's int8 kernels" : products == 1 ? "FP4, one product (timing only: the split, the traffic, a third of the products)" : products == 3 ? "FP4, three products" : "FP4, four products", us[products], us[products] * 40.0 / T,
                            us[products] / std::max(us[0], 1e-3f));
        }
    }
}
