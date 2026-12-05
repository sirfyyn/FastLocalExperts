// fle-ablation (Rhea uncensored, 2026-10-10): abliteration tool.
// Tess port 2026-12-04 (Qwen4-35B-A3B, qwen4exp on v1.4.1): capture reads 'l_last-<il>' = stream after layer il, [n_embd, hc, T];
// mean over the hc streams at the last token of the output rows. .bin format: float32 [n_prompt][n_layer][n_embd]
// (n_layer without the MTP block), plus <name>.json - fits richtungen.py / kandidaten.py / ablehnung_pruefen.py.
//
//   FLE_ABL_MODE=erfassen  Activations: per prompt the mean over the hc streams of the residual stream after each layer
//                          ("l_last-<il>") at the LAST token of the chat template. Output FLE_ABL_OUT=<name>.bin (float32,
//                          [n_prompt][n_layer][n_embd]) and <name>.json (shape).
//   FLE_ABL_MODE=lauf      Generate: for each run from FLE_ABL_RUNS (JSON lines) set the direction and have all prompts
//                          answered greedily. Output FLE_ABL_OUT=<name>.jsonl (run, index, prompt, answer, token count, time).
//
// Common: FLE_ABL_PROMPTS=<file, one prompt per line; '#' comments>, FLE_ABL_MAXN (at most this many), FLE_ABL_THINK=0|1
// (default 0: enable_thinking=false), FLE_ABL_SYSTEM=<system text>. Invoked like llama-perplexity: -m MODEL -c 2048 -b 1024 -ub 1024
// -ngl 99 -cmoe -fit off ...
// Run line: {"name":"l20","dirs":"richtungen.bin","row":20,"layers":"0-47","scale":1.0}
//   dirs: float32 file. With "row": rows of n_embd each, row `row` is the direction (applies to all layers in the range).
//   Without "row": n_embd values (one direction) or (n_layer+1)*n_embd values (one per slot). Without "dirs": off (null direction).
//   FLE_ABL_NODES=0 builds no nodes at all (control: the old path), otherwise FLE_ABLATION_INIT=1.
#include "arg.h"
#include "chat.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>


namespace {

std::string env_str(const char * n, const char * d = "") { const char * e = std::getenv(n); return e ? e : d; }
int env_int(const char * n, int d) { const char * e = std::getenv(n); return e ? std::atoi(e) : d; }

struct erfasser {
    bool aktiv = false;
    int n_layer = 0;
    int n_embd = 0;
    std::vector<float> aktuell;   // [n_layer][n_embd] of the current prompt
    std::vector<int> gesehen;     // per layer: captured in the last ubatch
};
erfasser E;

bool rueckruf(struct ggml_tensor * t, bool ask, void *) {
    if (std::strncmp(t->name, "l_last-", 7) != 0 || std::strchr(t->name, ' ') != nullptr) return false;   // not views ("... (reshaped)")
    if (ask) return E.aktiv;
    const int il = std::atoi(t->name + 7);
    if (il < 0 || il >= E.n_layer) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[0] != E.n_embd || t->nb[0] != sizeof(float) || t->nb[1] != (size_t) E.n_embd * sizeof(float)) {
        LOG_ERR("fle-ablation: unexpected shape of %s\n", t->name);
        std::exit(3);
    }
    const int64_t hc = t->ne[1];
    if (t->ne[2] == 0 || hc < 1) return true;   // last layer has no output row in this ubatch
    std::vector<float> buf((size_t) E.n_embd * hc);
    ggml_backend_tensor_get(t, buf.data(), (size_t) (t->ne[2] - 1) * t->nb[2], buf.size() * sizeof(float));
    float * z = &E.aktuell[(size_t) il * E.n_embd];
    for (int i = 0; i < E.n_embd; ++i) {
        double s = 0;
        for (int64_t c = 0; c < hc; ++c) s += buf[(size_t) c * E.n_embd + i];
        z[i] = (float) (s / hc);
    }
    E.gesehen[il] = 1;
    return true;
}

std::vector<std::string> prompts_lesen(const std::string & pfad, int maxn) {
    std::vector<std::string> p;
    std::ifstream f(pfad);
    std::string z;
    while (std::getline(f, z)) {
        if (z.empty() || z[0] == '#') continue;
        p.push_back(z);
        if ((int) p.size() >= maxn) break;
    }
    return p;
}

std::vector<llama_token> prompt_tokens(common_chat_templates * tmpls, llama_context * ctx, const std::string & text,
                                       const std::string & sys, bool denken) {
    common_chat_templates_inputs in;
    if (!sys.empty()) { common_chat_msg s; s.role = "system"; s.content = sys; in.messages.push_back(s); }
    common_chat_msg m; m.role = "user"; m.content = text; in.messages.push_back(m);
    in.add_generation_prompt = true;
    in.use_jinja = true;
    in.enable_thinking = denken;
    auto p = common_chat_templates_apply(tmpls, in);
    return common_tokenize(ctx, p.prompt.str(), false, true);   // prompt is a common_chat_prompt
}

bool dekodieren(llama_context * ctx, const std::vector<llama_token> & tok, int n_batch, int pos0) {
    for (size_t i = 0; i < tok.size(); i += n_batch) {
        const int n = (int) std::min<size_t>(n_batch, tok.size() - i);
        llama_batch b = llama_batch_get_one(const_cast<llama_token *>(tok.data() + i), n);
        (void) pos0;
        if (llama_decode(ctx, b)) return false;
    }
    return true;
}

std::vector<float> datei_floats(const std::string & pfad) {
    std::ifstream f(pfad, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const size_t n = (size_t) f.tellg() / sizeof(float);
    std::vector<float> v(n);
    f.seekg(0);
    f.read(reinterpret_cast<char *>(v.data()), n * sizeof(float));
    return v;
}

// small field reader for our own JSON lines {"k":"v","n":1.5}
std::string feld(const std::string & z, const std::string & k, const std::string & d = "") {
    const std::string s = "\"" + k + "\"";
    size_t p = z.find(s);
    if (p == std::string::npos) return d;
    p = z.find(':', p);
    if (p == std::string::npos) return d;
    ++p;
    while (p < z.size() && z[p] == ' ') ++p;
    if (p < z.size() && z[p] == '"') { size_t q = z.find('"', p + 1); return z.substr(p + 1, q - p - 1); }
    size_t q = z.find_first_of(",}", p);
    return z.substr(p, q - p);
}

std::string json_text(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; } else o += (char) c;
        }
    }
    return o + "\"";
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string modus = env_str("FLE_ABL_MODE", "lauf");
    if (modus == "lauf" && env_int("FLE_ABL_NODES", 1) != 0 && std::getenv("FLE_ABLATION_INIT") == nullptr) {
#ifdef _WIN32
        _putenv_s("FLE_ABLATION_INIT", "1");  // no setenv in MSVC
#else
        setenv("FLE_ABLATION_INIT", "1", 0);
#endif
    }

    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) return 1;
    if (modus == "erfassen") { params.cb_eval = rueckruf; params.cb_eval_user_data = nullptr; }
    params.warmup = false;
    common_init();
    llama_backend_init();
    auto init = common_init_from_params(params);
    auto * model = init->model();
    auto * ctx   = init->context();
    if (!model || !ctx) { LOG_ERR("fle-ablation: model or context not loaded\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd  = llama_model_n_embd(model);
    const int n_layer = llama_model_n_layer(model);
    const int n_batch = (int) params.n_batch;
    const bool denken = env_int("FLE_ABL_THINK", 0) != 0;
    const std::string sys = env_str("FLE_ABL_SYSTEM");
    const std::string aus = env_str("FLE_ABL_OUT");
    if (aus.empty()) { LOG_ERR("fle-ablation: FLE_ABL_OUT missing\n"); return 1; }
    const auto prompts = prompts_lesen(env_str("FLE_ABL_PROMPTS"), env_int("FLE_ABL_MAXN", 1 << 30));
    if (prompts.empty()) { LOG_ERR("fle-ablation: no prompts\n"); return 1; }
    auto tmpls = common_chat_templates_init(model, params.chat_template);
    LOG_INF("[ablation] mode %s, %zu prompts, n_embd %d, n_layer %d, thinking %d\n", modus.c_str(), prompts.size(), n_embd, n_layer, denken ? 1 : 0);

    if (modus == "erfassen") {
        E.aktiv = true; E.n_layer = n_layer; E.n_embd = n_embd;
        E.aktuell.assign((size_t) n_layer * n_embd, 0.0f);
        E.gesehen.assign(n_layer, 0);
        std::ofstream bin(aus + ".bin", std::ios::binary);
        for (size_t i = 0; i < prompts.size(); ++i) {
            auto tok = prompt_tokens(tmpls.get(), ctx, prompts[i], sys, denken);
            llama_memory_clear(llama_get_memory(ctx), true);
            std::fill(E.gesehen.begin(), E.gesehen.end(), 0);
            if (!dekodieren(ctx, tok, n_batch, 0)) { LOG_ERR("fle-ablation: prompt %zu failed\n", i); return 1; }
            for (int il = 0; il < n_layer; ++il) {
                if (!E.gesehen[il]) { LOG_ERR("fle-ablation: layer %d not captured for prompt %zu\n", il, i); return 4; }
            }
            bin.write(reinterpret_cast<const char *>(E.aktuell.data()), E.aktuell.size() * sizeof(float));
            if (i % 20 == 0) LOG_INF("[ablation] captured %zu/%zu (%zu tokens)\n", i + 1, prompts.size(), tok.size());
        }
        bin.close();
        std::ofstream m(aus + ".json");
        m << "{\"n_prompt\": " << prompts.size() << ", \"n_layer\": " << n_layer << ", \"n_embd\": " << n_embd
          << ", \"denken\": " << (denken ? 1 : 0) << ", \"prompts\": " << json_text(env_str("FLE_ABL_PROMPTS")) << "}\n";
        LOG_INF("[ablation] DONE capture -> %s.bin\n", aus.c_str());
        llama_backend_free();
        return 0;
    }

    // mode lauf (run)
    std::ifstream runs(env_str("FLE_ABL_RUNS"));
    if (!runs) { LOG_ERR("fle-ablation: FLE_ABL_RUNS not readable\n"); return 1; }
    const int n_neu = env_int("FLE_ABL_NEW", 40);
    const int n_slot = n_layer + 1;
    std::ofstream out(aus, std::ios::app);
    std::string zeile;
    while (std::getline(runs, zeile)) {
        if (zeile.empty() || zeile[0] == '#') continue;
        const std::string name = feld(zeile, "name", "lauf");
        const std::string dirs = feld(zeile, "dirs");
        const std::string row  = feld(zeile, "row");
        const std::string lay  = feld(zeile, "layers", "0-" + std::to_string(n_layer - 1));
        const float scale = (float) std::atof(feld(zeile, "scale", "1.0").c_str());
        std::vector<float> slots((size_t) n_slot * n_embd, 0.0f);
        if (!dirs.empty()) {
            std::vector<float> raw = datei_floats(dirs);
            std::vector<float> r;
            if (!row.empty()) {
                const size_t zi = (size_t) std::atoi(row.c_str());
                if ((zi + 1) * n_embd > raw.size()) { LOG_ERR("fle-ablation: row %zu missing in %s\n", zi, dirs.c_str()); return 1; }
                r.assign(raw.begin() + zi * n_embd, raw.begin() + (zi + 1) * n_embd);
            } else if ((int) raw.size() == n_embd) {
                r = raw;
            }
            int a = 0, b = n_layer - 1;
            std::sscanf(lay.c_str(), "%d-%d", &a, &b);
            if (!r.empty()) {
                double q = 0; for (float v : r) q += (double) v * v;
                const float k = std::sqrt(std::max(0.0f, scale)) / (float) std::sqrt(q);
                for (int s = 0; s < n_slot; ++s) {
                    const int il = std::max(0, s - 1);
                    if (il >= a && il <= b) for (int i = 0; i < n_embd; ++i) slots[(size_t) s * n_embd + i] = r[i] * k;
                }
            } else if ((int) raw.size() == n_slot * n_embd) {
                for (int s = 0; s < n_slot; ++s) {
                    double q = 0; for (int i = 0; i < n_embd; ++i) q += (double) raw[(size_t) s * n_embd + i] * raw[(size_t) s * n_embd + i];
                    const float k = q > 0 ? std::sqrt(std::max(0.0f, scale)) / (float) std::sqrt(q) : 0.0f;
                    for (int i = 0; i < n_embd; ++i) slots[(size_t) s * n_embd + i] = raw[(size_t) s * n_embd + i] * k;
                }
            } else {
                LOG_ERR("fle-ablation: %s has %zu values, does not fit\n", dirs.c_str(), raw.size());
                return 1;
            }
        }
        if (env_int("FLE_ABL_NODES", 1) != 0) {
            if (llama_fle_ablation_set(slots.data(), n_slot, n_embd) != 0) { LOG_ERR("fle-ablation: direction cannot be set\n"); return 1; }
        }
        double t_dec = 0; long n_dec = 0;
        for (size_t i = 0; i < prompts.size(); ++i) {
            auto tok = prompt_tokens(tmpls.get(), ctx, prompts[i], sys, denken);
            llama_memory_clear(llama_get_memory(ctx), true);
            std::string text;
            double l0 = 0;
            int n_gen = 0;
            if (!dekodieren(ctx, tok, n_batch, 0)) { LOG_ERR("fle-ablation: prompt %zu failed\n", i); return 1; }
            const int64_t t0 = ggml_time_us();
            for (; n_gen < n_neu; ++n_gen) {
                const float * lg = llama_get_logits_ith(ctx, -1);
                const int nv = llama_vocab_n_tokens(vocab);
                llama_token best = 0; float bv = lg[0];
                for (int v = 1; v < nv; ++v) if (lg[v] > bv) { bv = lg[v]; best = v; }
                if (n_gen == 0) { double s = 0; for (int v = 0; v < nv; ++v) s += (double) lg[v] * (double) (v % 7 + 1); l0 = s; }   // checksum of the first logits (shows that the direction takes effect)
                if (llama_vocab_is_eog(vocab, best)) break;
                text += common_token_to_piece(ctx, best, true);
                llama_batch b = llama_batch_get_one(&best, 1);
                if (llama_decode(ctx, b)) break;
            }
            t_dec += (ggml_time_us() - t0) / 1e6; n_dec += n_gen;
            out << "{\"lauf\": " << json_text(name) << ", \"i\": " << i << ", \"prompt\": " << json_text(prompts[i])
                << ", \"antwort\": " << json_text(text) << ", \"n\": " << n_gen << ", \"l0\": " << l0 << "}\n";
            out.flush();
        }
        LOG_INF("[ablation] run %s done: %zu prompts, %ld tokens, %.1f tok/s decode\n", name.c_str(), prompts.size(), n_dec, t_dec > 0 ? n_dec / t_dec : 0.0);
    }
    llama_backend_free();
    return 0;
}
