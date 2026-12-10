// kld-decode.cpp - Basalt-Port M2d, S3: KLD gegen BF16-Referenzdateien ueber den DECODE-Weg.
//
// Wie `llama-perplexity --kl-divergence --kl-divergence-base DATEI` (gleiche Datei, gleiche Auswertung, gleiche Positionen: je Stueck
// von n_ctx Token zaehlen die Positionen n_ctx/2 .. n_ctx-2), aber:
//   * die erste Haelfte eines Stuecks (Positionen 0 .. n_ctx/2-1, BOS am Stueckanfang) wird als Prefill gerechnet (ein Block, n_batch/n_ubatch wie ueblich);
//   * die zweite Haelfte wird Token fuer Token als Ein-Token-Schritte (T = 1) gerechnet, teacher-forced mit den Texttoken (Position p wird mit
//     Texttoken p eingespeist, die Logits dieses Schritts stehen gegen die Bezugslogits der Position p);
//   * die Logits jedes Schritts werden gesammelt und am Ende des Stuecks mit denselben Funktionen wie in llama-perplexity ausgewertet.
//
// Aufruf wie llama-perplexity:  kld-decode -m MODELL --ple PLE -ngl 99 -fa on -c 2048 -t 8 -ctk f16 -ctv f16 -f TEXT --kl-divergence-base BEZUG.kld [--chunks N]
//   (--kl-divergence wird nicht gebraucht; es wird ignoriert).
// Umgebung:
//   KLD_DECODE_WIN=W       S4: der Decode-Teil in Fenstern zu W Token (alle Zeilen Ausgabe; teacher-forced, also alle angenommen)
//   KLD_DECODE_PREFILL=1   Kontrolle: Stueck als EIN Prefill-Block (wie llama-perplexity), nur andere Auswertungsschleife
//   KLD_DECODE_TSV=DATEI   je Position eine Zeile: Stueck Position KLD Top-1-gleich nll p_diff (zum Vergleich zweier Laeufe)
//   KLD_DECODE_LOGITS=DATEI schreibt die Logits der ersten N=KLD_DECODE_LOGITS_N Positionen je Stueck nicht - nicht implementiert
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>

struct kl_divergence_result {
    double sum_nll          = 0.0;
    double sum_nll2         = 0.0;
    double sum_nll_base     = 0.0;
    double sum_nll_base2    = 0.0;
    double sum_nll_nll_base = 0.0;
    double sum_kld          = 0.0;
    double sum_kld2         = 0.0;
    double sum_p_diff       = 0.0;
    double sum_p_diff2      = 0.0;
    double sum_p_diff4      = 0.0;
    float  max_p_diff       = 0.0f;
    size_t n_same_top       = 0;
    size_t count            = 0;
};

// unveraendert aus perplexity.cpp (log_softmax gegen die Bezugs-Logwahrscheinlichkeiten), ausser dem Zusatz same_top_out
static std::pair<double, float> log_softmax(int n_vocab, const float * logits, const uint16_t * base_log_prob, int tok, kl_divergence_result & kld, uint8_t * same_top_out, float * nll_out) {
    float max_logit = logits[0];
    int imax = 0;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            imax = i;
        }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += expf(logits[i] - max_logit);
    }
    const float log_sum_exp = log(sum_exp);
    const float * d = (const float *)base_log_prob;
    const float scale = d[0];
    const float min_log_prob = d[1];
    base_log_prob += 4;

    const float nll = max_logit + log_sum_exp - logits[tok];
    kld.sum_nll  += nll;
    kld.sum_nll2 += nll*nll;

    const float nll_base = -(scale*base_log_prob[tok] + min_log_prob);
    kld.sum_nll_base  += nll_base;
    kld.sum_nll_base2 += nll_base*nll_base;

    kld.sum_nll_nll_base += nll*nll_base;

    max_logit += log_sum_exp;
    double sum = 0;
    int imax_base = -1;
    float p_log_base_max = 0;
    for (int i = 0; i < n_vocab; ++i) {
        const float p_log_base = scale*base_log_prob[i] + min_log_prob;
        if (i == 0 || p_log_base > p_log_base_max) {
            p_log_base_max = p_log_base;
            imax_base = i;
        }
        if (p_log_base > -16.f) {
            const float p_base = expf(p_log_base);
            sum += p_base * (p_log_base - logits[i] + max_logit);
        }
    }
    kld.sum_kld  += sum;
    kld.sum_kld2 += sum*sum;
    ++kld.count;
    if (imax == imax_base) {
        ++kld.n_same_top;
    }
    *same_top_out = imax == imax_base ? 1 : 0;
    *nll_out = nll;

    const float p_base = expf(-nll_base);
    const float p = expf(-nll);
    const float p_diff = p - p_base;
    kld.sum_p_diff  += p_diff;
    const double p_diff2 = p_diff*p_diff;
    kld.sum_p_diff2 += p_diff2;
    kld.sum_p_diff4 += p_diff2*p_diff2;
    kld.max_p_diff = std::max(kld.max_p_diff, std::fabs(p_diff));

    return std::make_pair(sum, p_diff);
}

static void process_logits(int n_vocab, const float * logits, const int * tokens, int n_token,
        std::vector<std::thread> & workers, const std::vector<uint16_t> & base_log_probs, kl_divergence_result & kld,
        float * kld_values, float * p_diff_values, uint8_t * same_top, float * nll_values) {
    std::mutex mutex;
    const int nv = 2*((n_vocab + 1)/2) + 4;
    int counter = 0;
    auto compute = [&mutex, &counter, &base_log_probs, &kld, n_vocab, logits, tokens, n_token, nv, kld_values, p_diff_values, same_top, nll_values] () {
        kl_divergence_result local_kld;
        while (true) {
            std::unique_lock<std::mutex> lock(mutex);
            int i = counter++;
            if (i >= n_token) {
                kld.sum_nll          += local_kld.sum_nll;
                kld.sum_nll2         += local_kld.sum_nll2;
                kld.sum_nll_base     += local_kld.sum_nll_base;
                kld.sum_nll_base2    += local_kld.sum_nll_base2;
                kld.sum_nll_nll_base += local_kld.sum_nll_nll_base;
                kld.sum_kld          += local_kld.sum_kld;
                kld.sum_kld2         += local_kld.sum_kld2;
                kld.sum_p_diff       += local_kld.sum_p_diff;
                kld.sum_p_diff2      += local_kld.sum_p_diff2;
                kld.sum_p_diff4      += local_kld.sum_p_diff4;
                kld.n_same_top       += local_kld.n_same_top;
                kld.max_p_diff        = std::max(kld.max_p_diff, local_kld.max_p_diff);
                kld.count            += local_kld.count;
                break;
            }
            lock.unlock();
            std::pair<double, float> v = log_softmax(n_vocab, logits + size_t(i)*n_vocab, base_log_probs.data() + size_t(i)*nv, tokens[i+1], local_kld, same_top + i, nll_values + i);
            kld_values[i]    = (float)v.first;
            p_diff_values[i] = v.second;
        }
    };
    for (auto & w : workers) {
        w = std::thread(compute);
    }
    compute();
    for (auto & w : workers) {
        w.join();
    }
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.n_ctx = 512;
    params.escape = false;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }
    const int32_t n_ctx_arg = params.n_ctx;
    params.n_parallel = 1;        // ein Stueck zur Zeit, eine Sequenz
    params.n_ctx = n_ctx_arg;
    params.n_batch = std::min(params.n_batch, params.n_ctx);

    const bool prefill_only = std::getenv("KLD_DECODE_PREFILL") != nullptr;
    const int win = std::getenv("KLD_DECODE_WIN") != nullptr ? std::max(1, std::min(8, std::atoi(std::getenv("KLD_DECODE_WIN")))) : 1;
    const char * tsv_path = std::getenv("KLD_DECODE_TSV");

    llama_backend_init();
    llama_numa_init(params.numa);
    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("%s: Modell oder Kontext fehlt\n", __func__);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (params.logits_file.empty()) {
        LOG_ERR("%s: --kl-divergence-base DATEI fehlt\n", __func__);
        return 1;
    }
    std::ifstream in(params.logits_file.c_str(), std::ios::binary);
    if (!in) {
        LOG_ERR("%s: kann %s nicht oeffnen\n", __func__, params.logits_file.c_str());
        return 1;
    }
    {
        char check[9]; check[8] = 0;
        in.read(check, 8);
        if (in.fail() || strncmp("_logits_", check, 8) != 0) {
            LOG_ERR("%s: %s ist keine Logits-Datei\n", __func__, params.logits_file.c_str());
            return 1;
        }
    }
    uint32_t n_ctx;
    in.read((char *)&n_ctx, sizeof(n_ctx));
    if ((int) n_ctx > llama_n_ctx(ctx)) {
        LOG_ERR("%s: Bezug mit n_ctx %u, Kontext %d: -c erhoehen\n", __func__, n_ctx, llama_n_ctx(ctx));
        return 1;
    }
    int n_vocab, n_chunk;
    in.read((char *)&n_vocab, sizeof(n_vocab));
    in.read((char *)&n_chunk, sizeof(n_chunk));
    if (in.fail()) {
        LOG_ERR("%s: Kopf nicht lesbar\n", __func__);
        return 1;
    }
    if (n_vocab != llama_vocab_n_tokens(vocab)) {
        LOG_ERR("%s: Vokabular passt nicht (%d gegen %d)\n", __func__, n_vocab, llama_vocab_n_tokens(vocab));
    }
    std::vector<llama_token> tokens(size_t(n_ctx) * n_chunk);
    if (in.read((char *)tokens.data(), tokens.size()*sizeof(tokens[0])).fail()) {
        LOG_ERR("%s: Token nicht lesbar\n", __func__);
        return 1;
    }
    const int n_chunk_file = n_chunk;
    int n_chunk_run = n_chunk;
    if (params.n_chunks >= 0 && params.n_chunks < n_chunk) {
        n_chunk_run = params.n_chunks;
    }

    const int nv = 2*((n_vocab + 1)/2) + 4;
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    const int first = n_ctx/2;
    const int n_eval = n_ctx - 1 - first;   // ausgewertete Positionen je Stueck
    const int n_batch = params.n_batch;

    common_batch batch(ctx);
    std::vector<uint16_t> log_probs_uint16(size_t(n_eval) * nv);
    std::vector<float>    kld_values(size_t(n_eval)*n_chunk_run);
    std::vector<float> p_diff_values(size_t(n_eval)*n_chunk_run);
    std::vector<float>   nll_values(size_t(n_eval)*n_chunk_run);
    std::vector<uint8_t> same_top(size_t(n_eval)*n_chunk_run);
    std::vector<float> logits(size_t(n_eval + 1) * n_vocab);   // +1: im Prefill-Modus liefert der Block auch die Logits der letzten Position

    LOG_INF("%s: %d von %d Stuecken, n_ctx=%u, Modus %s, n_batch=%d\n", __func__, n_chunk_run, n_chunk_file, n_ctx, prefill_only ? "PREFILL (Kontrolle)" : "Decode (erste Haelfte Prefill, zweite T=1)", n_batch);

    std::vector<std::thread> workers(std::thread::hardware_concurrency() - 1);

    auto mean_and_uncertainty = [] (double sum, double sum2, size_t count) {
        if (count < 1) {
            return std::make_pair(0., 0.);
        }
        double f = sum/count;
        double df = sum2/count - f*f;
        df = df > 0 && count > 10 ? sqrt(df/(count-1)) : 0.;
        return std::make_pair(f, df);
    };

    kl_divergence_result kld;
    auto    kld_ptr =    kld_values.data();
    auto p_diff_ptr = p_diff_values.data();
    auto nll_ptr    = nll_values.data();
    auto top_ptr    = same_top.data();
    FILE * tsv = tsv_path ? std::fopen(tsv_path, "w") : nullptr;
    if (tsv) {
        std::fprintf(tsv, "# stueck position kld same_top nll p_diff\n");
    }
    double t_prefill = 0, t_decode = 0;

    for (int i = 0; i < n_chunk_run; ++i) {
        const int start = i * n_ctx;
        llama_memory_clear(llama_get_memory(ctx), true);

        const auto token_org = tokens[start];
        if (add_bos) {
            tokens[start] = llama_vocab_bos(vocab);
        }
        const auto t0 = std::chrono::high_resolution_clock::now();
        if (prefill_only) {
            // wie llama-perplexity: alles in Bloecken zu n_batch, Logits ab Position first
            int n_out = 0;
            for (int j = 0; j * n_batch < (int) n_ctx; ++j) {
                const int bs = std::min((int) n_ctx - j*n_batch, n_batch);
                batch.clear();
                for (int k = 0; k < bs; ++k) {
                    const int pos = j*n_batch + k;
                    batch.add(tokens[start + pos], pos, 0, pos >= first);
                }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    LOG_ERR("%s: decode fehlgeschlagen\n", __func__);
                    return 1;
                }
                const int nb_out = std::max(0, std::min(j*n_batch + bs, (int) n_ctx) - std::max(j*n_batch, first));
                const auto * bl = llama_get_logits(ctx);
                std::copy(bl, bl + size_t(nb_out) * n_vocab, logits.begin() + size_t(n_out) * n_vocab);
                n_out += nb_out;
            }
            // die letzte Position (n_ctx-1) wird nicht ausgewertet; n_out = n_ctx - first = n_eval + 1
        } else {
            // Prefill 0 .. first-1
            for (int j = 0; j * n_batch < first; ++j) {
                const int bs = std::min(first - j*n_batch, n_batch);
                batch.clear();
                for (int k = 0; k < bs; ++k) {
                    const int pos = j*n_batch + k;
                    batch.add(tokens[start + pos], pos, 0, pos == first - 1);
                }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    LOG_ERR("%s: prefill fehlgeschlagen\n", __func__);
                    return 1;
                }
            }
            llama_synchronize(ctx);
            const auto t1 = std::chrono::high_resolution_clock::now();
            t_prefill += std::chrono::duration<double>(t1 - t0).count();
            // Decode first .. n_ctx-2, je ein Token
            // S4: KLD_DECODE_WIN=W: Fenster zu W Token (alle Zeilen Ausgabe, alle angenommen), das Muster der MTP-Pruefung; W = 1: ein Token je Schritt
            for (int pos = first; pos < (int) n_ctx - 1; pos += win) {
                const int nb = std::min(win, (int) n_ctx - 1 - pos);
                batch.clear();
                for (int kk = 0; kk < nb; ++kk) {
                    batch.add(tokens[start + pos + kk], pos + kk, 0, true);
                }
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    LOG_ERR("%s: decode fehlgeschlagen bei %d\n", __func__, pos);
                    return 1;
                }
                for (int kk = 0; kk < nb; ++kk) {
                    const float * lg = llama_get_logits_ith(ctx, nb == 1 ? -1 : kk);
                    std::copy(lg, lg + n_vocab, logits.begin() + size_t(pos + kk - first) * n_vocab);
                }
            }
            const auto t2 = std::chrono::high_resolution_clock::now();
            t_decode += std::chrono::duration<double>(t2 - t1).count();
        }
        tokens[start] = token_org;

        if (in.read((char *)log_probs_uint16.data(), log_probs_uint16.size()*sizeof(uint16_t)).fail()) {
            LOG_ERR("%s: Bezug fuer Stueck %d nicht lesbar\n", __func__, i);
            return 1;
        }
        process_logits(n_vocab, logits.data(), tokens.data() + start + first, n_eval,
                workers, log_probs_uint16, kld, kld_ptr, p_diff_ptr, top_ptr, nll_ptr);
        if (tsv) {
            for (int p = 0; p < n_eval; ++p) {
                std::fprintf(tsv, "%d %d %.6f %d %.5f %.6f\n", i, first + p, kld_ptr[p], (int) top_ptr[p], nll_ptr[p], p_diff_ptr[p]);
            }
            std::fflush(tsv);
        }
        kld_ptr += n_eval; p_diff_ptr += n_eval; nll_ptr += n_eval; top_ptr += n_eval;

        auto kl_div = mean_and_uncertainty(kld.sum_kld, kld.sum_kld2, kld.count);
        double p_top_val = 1.*kld.n_same_top/kld.count;
        LOG("%4d  KLD %10.6lf +- %10.6lf   Same top p %7.3lf %%   (Prefill %.1f s, Decode %.1f s bisher)\n", i + 1, kl_div.first, kl_div.second, 100.0*p_top_val, t_prefill, t_decode);
    }
    if (tsv) {
        std::fclose(tsv);
    }

    LOG("\n");
    if (kld.count < 100) {
        return 0;
    }
    std::sort(kld_values.begin(), kld_values.end());
    auto log_ppl = mean_and_uncertainty(kld.sum_nll, kld.sum_nll2, kld.count);
    auto log_ppl_base = mean_and_uncertainty(kld.sum_nll_base, kld.sum_nll_base2, kld.count);
    LOG("====== Ergebnis (%s, %d Stuecke, %zu Positionen) ======\n", prefill_only ? "PREFILL" : "DECODE", n_chunk_run, kld.count);
    LOG("Mean PPL(Q)                   : %10.6lf\n", exp(log_ppl.first));
    LOG("Mean PPL(base)                : %10.6lf\n", exp(log_ppl_base.first));
    auto kl_div = mean_and_uncertainty(kld.sum_kld, kld.sum_kld2, kld.count);
    LOG("Mean    KLD: %10.6lf +- %10.6lf\n", kl_div.first, kl_div.second);
    auto percentile = [] (std::vector<float> & values, float fraction) {
        float p = fraction*(values.size() - 1);
        size_t ip = size_t(p); p -= ip;
        return (1 - p)*values[ip] + p*values[std::min(ip+1, values.size()-1)];
    };
    LOG("Maximum KLD: %10.6f\n", kld_values.back());
    LOG("99.0%%   KLD: %10.6f\n", percentile(kld_values, 0.99f));
    LOG("Median  KLD: %10.6f\n", percentile(kld_values, 0.5f));
    const double same_top_p = 1.0*kld.n_same_top/kld.count;
    LOG("Same top p: %6.3lf +- %5.3lf %%\n", 100.0*same_top_p, 100.0*sqrt(same_top_p*(1.0 - same_top_p)/(kld.count - 1)));
    LOG("Zeit: Prefill %.1f s, Decode %.1f s (%.2f ms je Schritt)\n", t_prefill, t_decode, 1000.0 * t_decode / std::max<size_t>(1, kld.count));

    llama_backend_free();
    return 0;
}
