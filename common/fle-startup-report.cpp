#include "fle-startup-report.h"

#include "common.h"
#include "fit.h"
#include "fle-defaults.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#if !defined(_WIN32)
#    include <unistd.h>
extern char ** environ;
#else
#    include <io.h>
#    define isatty _isatty
#    define fileno _fileno
#endif

namespace {

struct warn_entry {
    std::string first;
    int         count = 0;
    double      bytes = 0;
};

struct state_t {
    std::mutex                mtx;
    bool                      compact  = false;
    bool                      active   = false;
    bool                      bar_on   = false; // a progress line is on the screen
    std::string               offload;           // "42/42 layers to GPU"
    std::deque<std::string>   ring;              // the loader lines that were left out, shown when an error follows
    std::vector<std::string>  warn_order;
    std::map<std::string, warn_entry> warns;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    std::string               stage;
    std::chrono::steady_clock::time_point t_stage;
    // after the report, on a terminal: one line per finished request instead of the slot's eight
    int                       n_ctx_slot = 0;
    struct request_t {
        double pp_ms = 0, pp_tps = 0, tg_ms = 0, tg_tps = 0, acc = -1, mean_len = 0;
        int    pp_n = 0, tg_n = 0;
    };
    std::map<int, request_t>  requests; // by slot id
};

state_t & st() {
    static state_t s;
    return s;
}

bool starts(const char * s, const char * p) {
    return strncmp(s, p, strlen(p)) == 0;
}

// every FLE_* name in the sources and docs/fle/ENV.md, sorted (written at configure time)
const char * const k_fle_env_known[] = {
#include "fle-env-known.inc"
};

size_t edit_distance(const std::string & a, const std::string & b) {
    std::vector<size_t> prev(b.size() + 1), cur(b.size() + 1);
    for (size_t j = 0; j <= b.size(); j++) {
        prev[j] = j;
    }
    for (size_t i = 1; i <= a.size(); i++) {
        cur[0] = i;
        for (size_t j = 1; j <= b.size(); j++) {
            cur[j] = std::min({ prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1) });
        }
        std::swap(prev, cur);
    }
    return prev[b.size()];
}

// An FLE_* variable this engine does not read, but which is one or two letters away from one it does: a typo, said in
// the report. Names far from every known one stay silent (FLE Link's own FLE_HOME, FLE_ENGINE, ... are no typos).
std::string env_typo(const std::string & name) {
    const auto * b = std::begin(k_fle_env_known);
    const auto * e = std::end(k_fle_env_known);
    if (std::binary_search(b, e, name.c_str(), [](const char * x, const char * y) { return strcmp(x, y) < 0; })) {
        return "";
    }
    std::string best;
    size_t      best_d = 3;
    for (const auto * k = b; k != e; ++k) {
        const size_t d = edit_distance(name, *k);
        if (d < best_d) {
            best_d = d;
            best   = *k;
        }
    }
    return best;
}

// loader lines that the report replaces
bool is_noise(const char * m) {
    static const char * const prefixes[] = {
        "llama_model_loader:", "print_info:", "load:", "load_tensors:", "llama_context:", "llama_kv_cache:", "llama_memory_recurrent:",
        "sched_reserve:", "resolve_fused_ops:", "mtmd_model_loader:", "llama_prepare_model_devices:", "add:", "operator():", "load_hparams:",
        "common_init_result:", "common_init_from_params:", "common_speculative_init_result:", "clip_model_loader:", "clip_ctx:",
        "alloc_compute_meta:", "warmup:",
    };
    for (const char * p : prefixes) {
        if (starts(m, p)) {
            return true;
        }
    }
    return false;
}

std::string normalize(const char * m) {
    std::string k;
    for (const char * c = m; *c && *c != '\n'; c++) {
        if (*c >= '0' && *c <= '9') {
            if (k.empty() || k.back() != '#') {
                k += '#';
            }
        } else {
            k += *c;
        }
    }
    return k;
}

const char * hint_for(const std::string & msg) {
    struct H { const char * needle; const char * hint; };
    static const H hints[] = {
        { "unused tensor",        "tensors the architecture does not use (usually the MTP/draft block stored in the main file): harmless" },
        { "no API key is set",    "any web page open in your browser can send requests to this server, also on 127.0.0.1: set --api-key KEY (FLE Link sets one)" },
        { "failed to allocate",   "out of memory: lower -c or -ub, run --fit-report, or free memory (nvidia-smi)" },
        { "out of memory",        "out of memory: lower -c or -ub, run --fit-report, or free memory (nvidia-smi)" },
        { "cudaMalloc failed",    "out of memory on the GPU: lower -c or -ub, run --fit-report, or free VRAM (nvidia-smi)" },
        { "failed to mlock",      "raise the memory-lock limit (ulimit -l unlimited, or LimitMEMLOCK=infinity in the systemd unit), or drop --mlock" },
        { "mlock not supported",  "drop --mlock on this system" },
        { "possible training context overflow", "lower -c to the context the model was trained for; quality drops beyond it" },
        { "exceeds the training context",       "lower -c to the context the model was trained for; quality drops beyond it" },
        { "cache_reuse is not supported",       "drop --cache-reuse for this model, or for the images it is combined with" },
        { "--cache-idle-slots requires --cache-ram", "add --cache-ram N (MiB) or drop --cache-idle-slots" },
        { "failed to find free space in the KV cache", "raise -c or lower --parallel; the server retries with smaller batches" },
        { "cap image_max_tokens", "raise -ub so images get their full token budget" },
        { "error loading model",  "check the path and that the file is complete (size, SHA-256); the GGUF may need a newer FLE version" },
        { "failed to load model", "check the path and that the file is complete (size, SHA-256); the GGUF may need a newer FLE version" },
    };
    for (const auto & h : hints) {
        if (msg.find(h.needle) != std::string::npos) {
            return h.hint;
        }
    }
    return nullptr;
}

bool tty_both() {
    return isatty(fileno(stdout)) && isatty(fileno(stderr));
}

void clear_bar_locked(state_t & s) {
    if (s.bar_on) {
        fputs("\r\033[K", stderr);
        fflush(stderr);
        s.bar_on = false;
    }
}

// "srv  init: initializing, n_slots = 4, n_ctx_slot = 1024": the context of one slot, for the request lines
void note_slot_ctx(state_t & s, const char * msg) {
    if (const char * p = strstr(msg, "n_ctx_slot = ")) {
        s.n_ctx_slot = atoi(p + strlen("n_ctx_slot = "));
    }
}

bool log_filter(enum ggml_log_level level, std::vector<char> & mv) {
    const char * msg = mv.data();
    state_t & s = st();
    std::lock_guard<std::mutex> lk(s.mtx);
    if (!s.active) {
        return true;
    }
    if (level == GGML_LOG_LEVEL_INFO && starts(msg, "srv ")) {
        note_slot_ctx(s, msg);
    }
    if (level == GGML_LOG_LEVEL_INFO && starts(msg, "load_tensors: offloaded ")) {
        s.offload = msg + strlen("load_tensors: offloaded ");
        while (!s.offload.empty() && (s.offload.back() == '\n' || s.offload.back() == ' ')) {
            s.offload.pop_back();
        }
    }
    if (level == GGML_LOG_LEVEL_ERROR && !s.ring.empty()) {
        clear_bar_locked(s);
        fputs("fle: loader lines before the error:\n", stderr);
        for (const auto & l : s.ring) {
            fputs(l.c_str(), stderr);
        }
        s.ring.clear();
    }
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        const bool        unused = strstr(msg, "unused tensor") != nullptr;
        const std::string key    = unused ? std::string("model has unused tensor") : normalize(msg);
        auto it = s.warns.find(key);
        if (it == s.warns.end()) {
            s.warn_order.push_back(key);
            it = s.warns.emplace(key, warn_entry{}).first;
            it->second.first = msg;
            while (!it->second.first.empty() && it->second.first.back() == '\n') {
                it->second.first.pop_back();
            }
        }
        it->second.count++;
        if (unused) {
            const char * b = strstr(msg, "size = ");
            if (b) {
                it->second.bytes += atof(b + 7);
            }
            return false; // all of them are folded into the report
        }
        if (it->second.count > 1) {
            return false; // a repeat: the report names the count
        }
    }
    if (s.compact && level == GGML_LOG_LEVEL_INFO && is_noise(msg)) {
        s.ring.push_back(msg);
        if (s.ring.size() > 300) {
            s.ring.pop_front();
        }
        return false;
    }
    clear_bar_locked(s);
    return true;
}

void set_msg(std::vector<char> & mv, const std::string & text) {
    mv.assign(text.begin(), text.end());
    mv.push_back('\0');
}

std::string fmt_num(double v, int digits) {
    char b[32];
    snprintf(b, sizeof(b), "%.*f", digits, v);
    return b;
}

// The slot's lines of one request (server-context.cpp print_timings, release) become one line:
//   fle: slot 0  read 39 tok (20 cached) 82 t/s  wrote 17 tok 11.6 t/s  1.8 s  context 76 of 1024 (7 %)  draft 2.31/step
// The bookkeeping lines (slot chosen, task started, graphs reused, the 3-second progress) are dropped; every other line,
// warnings and errors above all, passes as it is. Only on a terminal (as the start report), never into a log file.
bool request_filter(enum ggml_log_level level, std::vector<char> & mv) {
    const char * msg = mv.data();
    if (level != GGML_LOG_LEVEL_INFO) {
        return true;
    }
    if (starts(msg, "srv ")) {
        std::lock_guard<std::mutex> lk(st().mtx);
        note_slot_ctx(st(), msg);
        return true;
    }
    if (!starts(msg, "slot ")) {
        return true;
    }
    int id = -1, task = -1, n = 0;
    if (sscanf(msg, "slot %*[^:]: id %d | task %d | %n", &id, &task, &n) < 2 || n <= 0) {
        return true;
    }
    const char * rest = msg + n;
    while (*rest == ' ') {
        rest++;
    }
    state_t & s = st();
    std::lock_guard<std::mutex> lk(s.mtx);
    auto & r = s.requests[id];
    if (starts(rest, "prompt eval time =")) {
        sscanf(rest, "prompt eval time = %lf ms / %d tokens (%*f ms per token, %lf", &r.pp_ms, &r.pp_n, &r.pp_tps);
        return false;
    }
    if (starts(rest, "eval time =")) {
        sscanf(rest, "eval time = %lf ms / %d tokens (%*f ms per token, %lf", &r.tg_ms, &r.tg_n, &r.tg_tps);
        return false;
    }
    if (starts(rest, "draft acceptance =")) {
        sscanf(rest, "draft acceptance = %lf (%*d accepted / %*d generated), mean len = %lf", &r.acc, &r.mean_len);
        return false;
    }
    if (starts(rest, "total time =") || starts(rest, "graphs reused =") || starts(rest, "graph reallocs =") ||
        starts(rest, "processing task") || starts(rest, "selected slot by") || starts(rest, "n_gen =")) {
        return false;
    }
    int n_tokens = 0;
    if (sscanf(rest, "stop processing: n_tokens = %d", &n_tokens) == 1) {
        if (r.pp_n == 0 && r.tg_n == 0) {
            s.requests.erase(id);
            return false; // a request that never ran (an error said why already)
        }
        std::string l = "fle: slot " + std::to_string(id) + "  read " + std::to_string(r.pp_n) + " tok";
        const int cached = n_tokens - r.pp_n - r.tg_n;
        if (cached > 0) {
            l += " (+" + std::to_string(cached) + " cached)";
        }
        if (r.pp_n > 0) {
            l += " " + fmt_num(r.pp_tps, r.pp_tps < 100 ? 1 : 0) + " t/s";
        }
        l += "  wrote " + std::to_string(r.tg_n) + " tok";
        if (r.tg_n > 0) {
            l += " " + fmt_num(r.tg_tps, 1) + " t/s";
        }
        l += "  " + fmt_num((r.pp_ms + r.tg_ms) / 1000.0, 1) + " s";
        if (s.n_ctx_slot > 0) {
            l += "  context " + std::to_string(n_tokens) + " of " + std::to_string(s.n_ctx_slot) + " (" +
                 std::to_string((int) (100.0 * n_tokens / s.n_ctx_slot + 0.5)) + " %)";
        }
        if (r.acc >= 0) {
            l += "  draft " + fmt_num(r.mean_len, 2) + "/step";
        }
        if (s.n_ctx_slot > 0 && n_tokens * 10 >= s.n_ctx_slot * 9) {
            l += "  -> the context is almost full: raise -c";
        }
        s.requests.erase(id);
        set_msg(mv, l + "\n");
        return true;
    }
    return true;
}

std::string basename_of(const std::string & p) {
    const size_t s = p.find_last_of("/\\");
    return s == std::string::npos ? p : p.substr(s + 1);
}

std::string mib(double v) {
    char b[32];
    snprintf(b, sizeof(b), "%.0f", v);
    return b;
}

void out(const std::string & line) {
    common_log_add(common_log_main(), GGML_LOG_LEVEL_INFO, "fle: %s\n", line.c_str());
}

std::string spec_label(const common_params & p) {
    std::string r;
    for (auto t : p.speculative.types) {
        const char * n = nullptr;
        switch (t) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      n = "MTP";      break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   n = "draft model"; break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   n = "Eagle3";   break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   n = "DFlash";   break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   n = "DSpark";   break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  n = "DFlash2";  break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: n = "LiliCorr"; break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    n = "n-gram";   break;
            default: break;
        }
        if (n && r.find(n) == std::string::npos) {
            r += (r.empty() ? "" : " + ") + std::string(n);
        }
    }
    return r;
}

} // namespace

void fle_startup_begin(const common_params & params) {
    (void) params;
    state_t & s = st();
    std::lock_guard<std::mutex> lk(s.mtx);
    s.t0 = std::chrono::steady_clock::now();
    const char * c = getenv("FLE_COMPACT_LOG");
    if (c && *c) {
        s.compact = atoi(c) != 0;
    } else {
        s.compact = isatty(fileno(stderr)) != 0;
    }
    if (common_log_get_verbosity_thold() > LOG_LEVEL_INFO) {
        s.compact = false; // -lv above info: the user asked for the details
    }
    s.active = true;
    common_log_set_filter(log_filter);
}

void fle_startup_load_progress(const char * stage, float progress) {
    static const bool enabled = [] {
        const char * e = getenv("FLE_PROGRESS");
        return (!e || atoi(e) != 0) && tty_both();
    }();
    if (!enabled) {
        return;
    }
    state_t & s = st();
    std::lock_guard<std::mutex> lk(s.mtx);
    const auto now = std::chrono::steady_clock::now();
    if (s.stage != stage) {
        s.stage   = stage;
        s.t_stage = now;
    }
    if (progress >= 1.0f) {
        clear_bar_locked(s);
        return;
    }
    const char * label = !strcmp(stage, "mmproj_model") ? "vision projector" : !strcmp(stage, "spec_model") ? "draft head" : "model";
    const double elapsed = std::chrono::duration<double>(now - s.t_stage).count();
    char eta[48] = "";
    if (progress > 0.03f && elapsed > 1.0) {
        const double left = elapsed * (1.0 - progress) / progress;
        if (left >= 60) {
            snprintf(eta, sizeof(eta), "  %d min %02d s left", (int) (left / 60), (int) left % 60);
        } else {
            snprintf(eta, sizeof(eta), "  %d s left", (int) (left + 0.5));
        }
    }
    const int width = 28;
    const int filled = (int) (progress * width);
    std::string bar;
    for (int i = 0; i < width; i++) {
        bar += i < filled ? '#' : '.';
    }
    fprintf(stderr, "\rfle: loading %-16s [%s] %3d%%%s\033[K", label, bar.c_str(), (int) (progress * 100), eta);
    fflush(stderr);
    s.bar_on = true;
}

void fle_startup_report(const common_params & p, const llama_context * ctx) {
    state_t & s = st();
    {
        std::lock_guard<std::mutex> lk(s.mtx);
        clear_bar_locked(s);
    }
    // everything queued so far is printed before the block, then the filter is taken out
    common_log_flush(common_log_main());

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - s.t0).count();
    const llama_model * model = ctx ? llama_get_model(ctx) : nullptr;

    out("---- start report ----------------------------------------------------------");
    if (model) {
        char desc[256] = "";
        char name[256] = "";
        llama_model_desc(model, desc, sizeof(desc));
        if (llama_model_meta_val_str(model, "general.name", name, sizeof(name)) < 0) {
            name[0] = 0;
        }
        char line[512];
        snprintf(line, sizeof(line), "model    %s%s%s  (%s, %.1f GiB, %.1f B parameters)", name, name[0] ? "" : "", "", desc,
                 llama_model_size(model) / 1073741824.0, llama_model_n_params(model) / 1e9);
        std::string l = line;
        if (const char * r = getenv("FLE_RECIPE_ACTIVE")) {
            l += std::string("  [recipe ") + r + "]";
        }
        out(l);
        out("file     " + p.model.path);
    }
    if (ctx) {
        char line[512];
        snprintf(line, sizeof(line), "context  %u tokens (model trained for %d), %u slot%s, batch %u / ub %u, KV %s/%s, flash-attn %s", llama_n_ctx(ctx),
                 model ? llama_model_n_ctx_train(model) : 0, llama_n_seq_max(ctx), llama_n_seq_max(ctx) == 1 ? "" : "s", llama_n_batch(ctx),
                 llama_n_ubatch(ctx), ggml_type_name(p.cache_type_k), ggml_type_name(p.cache_type_v),
                 p.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED ? "off" : p.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_ENABLED ? "on" : "auto");
        out(line);
    }
    // copied out first: out() logs, which runs the filter, which takes the same lock (with -lv 4 the loader's
    // "offloaded" line reaches the filter, and printing it under the lock hung the server before its first request)
    std::string offload;
    {
        std::lock_guard<std::mutex> lk(s.mtx);
        offload = s.offload;
    }
    if (!offload.empty()) {
        out("layers   " + offload);
    }
    if (ctx) {
        const auto rows = common_memory_breakdown_rows(ctx);
        constexpr double M = 1024.0 * 1024.0;
        for (const auto & r : rows) {
            const double self = (double) (r.model + r.context + r.compute) / M;
            std::string  l    = "memory   " + r.name;
            if (r.kind == common_memory_breakdown_row::DEVICE) {
                l += " (" + r.description + "): weights " + mib((double) r.model / M) + " + KV/states " + mib((double) r.context / M) +
                     " + compute " + mib((double) r.compute / M) + " = " + mib(self) + " MiB of " + mib((double) r.total / M) +
                     " MiB, " + mib((double) r.free / M) + " MiB free";
            } else {
                if (self < 1.0) {
                    continue;
                }
                l += ": " + mib(self) + " MiB (weights " + mib((double) r.model / M) + ", context " + mib((double) r.context / M) + ")";
            }
            out(l);
        }
    }
    const std::string spec = spec_label(p);
    if (!spec.empty()) {
        std::string l = "draft    " + spec;
        if (p.speculative.draft.n_max > 0) {
            l += ", up to " + std::to_string(p.speculative.draft.n_max) + " tokens";
        }
        if (!p.speculative.draft.mparams.path.empty()) {
            l += ", " + basename_of(p.speculative.draft.mparams.path);
        }
        out(l);
    }
    if (!p.mmproj.path.empty() && !p.no_mmproj) {
        out(std::string("vision   ") + basename_of(p.mmproj.path) + (p.mmproj_use_gpu ? " (on the GPU)" : " (on the CPU)"));
    }
    // switches: what is set in the environment, plus the defaults that are on
    {
        std::vector<std::string> sw;
#if !defined(_WIN32)
        for (char ** e = environ; e && *e; e++) {
            if (starts(*e, "FLE_") && !starts(*e, "FLE_RECIPE_") && !starts(*e, "FLE_FIT_") && !starts(*e, "FLE_COMPACT_LOG") &&
                !starts(*e, "FLE_PROGRESS")) {
                sw.push_back(*e);
            }
        }
#endif
        std::sort(sw.begin(), sw.end());
        for (const auto & x : sw) {
            const std::string name = x.substr(0, x.find('='));
            const std::string near = env_typo(name);
            if (!near.empty()) {
                out("warning  " + name + " is not a switch of this engine; did you mean " + near + "? (it has no effect)");
            }
        }
        std::string l;
        for (const auto & x : sw) {
            if (l.size() + x.size() > 100) {
                out("switches " + l);
                l.clear();
            }
            l += (l.empty() ? "" : " ") + x;
        }
        if (!l.empty()) {
            out("switches " + l);
        }
        std::string d;
        for (const char * n : { "FLE_RS_VIEW", "FLE_SAMPLE_TOPK", "FLE_CKPT_PRAEFIX", "FLE_CACHE_LOAD_PIN" }) {
            if (fle_default_on(n)) {
                d += (d.empty() ? "" : " ") + std::string(n + 4);
            }
        }
        out("defaults on: " + (d.empty() ? std::string("none") : d));
    }
    // warnings, folded
    // copied out first: out() logs, which runs the filter, which takes the same lock
    std::vector<std::pair<std::string, warn_entry>> warns;
    {
        std::lock_guard<std::mutex> lk(s.mtx);
        for (const auto & key : s.warn_order) {
            warns.emplace_back(key, s.warns[key]);
        }
    }
    {
        for (const auto & kw : warns) {
            const std::string & key = kw.first;
            const warn_entry  & w   = kw.second;
            std::string        txt = w.first;
            if (txt.size() > 110) {
                txt = txt.substr(0, 107) + "...";
            }
            const bool folded = w.count > 1 || key == "model has unused tensor";
            std::string l = "warning  ";
            if (folded) {
                l += std::to_string(w.count) + " x ";
                l += key == "model has unused tensor" ? "model has unused tensor (" + mib(w.bytes / 1048576.0) + " MiB in total, ignored)" : txt;
            } else {
                l += txt;
            }
            out(l);
            if (const char * h = hint_for(w.first)) {
                out(std::string("         -> ") + h);
            }
        }
    }
    {
        char line[96];
        snprintf(line, sizeof(line), "loaded in %.1f s", secs);
        out(line);
    }
    out("-----------------------------------------------------------------------------");

    common_log_flush(common_log_main());
    bool compact = false;
    {
        std::lock_guard<std::mutex> lk(s.mtx);
        s.active = false;
        compact  = s.compact;
    }
    // on a terminal one line per request from here on (FLE_REQUEST_LOG=0 keeps the slot's own lines); otherwise nothing
    const char * rl = getenv("FLE_REQUEST_LOG");
    common_log_set_filter(compact && !(rl && *rl && atoi(rl) == 0) ? request_filter : nullptr);
}
