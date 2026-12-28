#include "fle-basalt.h"

#ifdef FLE_BASALT_DECODE

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace {

fle_basalt_api g_api;
const fle_basalt_api * g_ptr = nullptr;
std::once_flag g_once;

bool env_on(const char * name) {
    const char * v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

// the directory of the library this code lives in (libllama.so), where libfle-basalt.so sits next to it
std::string own_dir() {
    Dl_info info;
    if (dladdr((void *) &fle_basalt_get, &info) == 0 || info.dli_fname == nullptr) {
        return std::string();
    }
    std::string p = info.dli_fname;
    const size_t slash = p.rfind('/');
    return slash == std::string::npos ? std::string() : p.substr(0, slash + 1);
}

template <typename F> bool resolve(void * h, const char * name, F & out) {
    out = (F) dlsym(h, name);
    if (out == nullptr) {
        std::fprintf(stderr, "fle-basalt: symbol %s missing in the library\n", name);
        return false;
    }
    return true;
}

void load_once() {
    if (!env_on("FLE_BASALT")) {
        return;
    }
    const char * from_env = std::getenv("FLE_BASALT_LIB");
    const std::string dir = own_dir();
    const std::string candidates[3] = {
        from_env != nullptr ? std::string(from_env) : std::string(),
        dir.empty() ? std::string() : dir + "libfle-basalt.so",
        "libfle-basalt.so",
    };
    void * h = nullptr;
    std::string used;
    std::string last_err;
    for (const std::string & c : candidates) {
        if (c.empty()) {
            continue;
        }
        h = dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (h != nullptr) {
            used = c;
            break;
        }
        const char * e = dlerror();
        last_err = e != nullptr ? e : "";
    }
    if (h == nullptr) {
        std::fprintf(stderr, "fle-basalt: FLE_BASALT=1 but libfle-basalt.so cannot be loaded (%s); keeping the ggml decode path\n",
                     last_err.c_str());
        return;
    }

    fle_basalt_api a;
    a.handle = h;
    const bool ok = resolve(h, "fle_basalt_api_version", a.api_version) && resolve(h, "fle_basalt_version", a.version) &&
                    resolve(h, "fle_basalt_selftest", a.selftest) && resolve(h, "fle_basalt_init", a.init) &&
                    resolve(h, "fle_basalt_shutdown", a.shutdown) && resolve(h, "fle_basalt_window", a.window) &&
                    resolve(h, "fle_basalt_commit", a.commit) && resolve(h, "fle_basalt_handover_in", a.handover_in) &&
                    resolve(h, "fle_basalt_handover_out", a.handover_out) && resolve(h, "fle_basalt_invalidate", a.invalidate);
    if (!ok) {
        std::fprintf(stderr, "fle-basalt: %s does not match the interface; keeping the ggml decode path\n", used.c_str());
        dlclose(h);
        return;
    }
    // S2a: the shadow functions (the library of step S1 has none: API version 1 is refused below)
    resolve(h, "fle_basalt_shadow_handover", a.shadow_handover);
    resolve(h, "fle_basalt_shadow_step", a.shadow_step);
    resolve(h, "fle_basalt_shadow_stats", a.shadow_stats);
    resolve(h, "fle_basalt_check_handover", a.check_handover);
    resolve(h, "fle_basalt_replace_step", a.replace_step);
    resolve(h, "fle_basalt_replace_writeback", a.replace_writeback);
    resolve(h, "fle_basalt_window_run", a.window_run);
    resolve(h, "fle_basalt_window_commit", a.window_commit);
    resolve(h, "fle_basalt_window_rows", a.window_rows);          // FLE_BASALT_VHEAD
    resolve(h, "fle_basalt_state_digest", a.state_digest);
    resolve(h, "fle_basalt_prompt_run", a.prompt_run);            // prefill stage 1b
    resolve(h, "fle_basalt_caps", a.caps);                       // API 12
    resolve(h, "fle_basalt_mtp_prompt", a.mtp_prompt);            // prefill: draft-context prompt ubatches
    resolve(h, "fle_basalt_mtp_init", a.mtp_init);                // V2 (Marble)
    resolve(h, "fle_basalt_mtp_shadow_step", a.mtp_shadow_step);
    resolve(h, "fle_basalt_mtp_vocab_add", a.mtp_vocab_add);
    resolve(h, "fle_basalt_mtp_vocab", a.mtp_vocab);              // V2c
    resolve(h, "fle_basalt_mtp_catchup", a.mtp_catchup);
    resolve(h, "fle_basalt_mtp_step", a.mtp_step);
    resolve(h, "fle_basalt_mem_info", a.mem_info);
    resolve(h, "fle_basalt_last_error", a.last_error);
    if (a.api_version() != FLE_BASALT_API_VERSION) {
        std::fprintf(stderr, "fle-basalt: %s has API version %d, FLE expects %d; keeping the ggml decode path\n", used.c_str(),
                     a.api_version(), FLE_BASALT_API_VERSION);
        dlclose(h);
        return;
    }

    const char * gpu_env = std::getenv("FLE_BASALT_GPU");
    const int gpu = gpu_env != nullptr ? std::atoi(gpu_env) : 0;
    char msg[256] = {0};
    const int rc = a.selftest(gpu, msg, sizeof(msg));
    if (rc != FLE_BASALT_OK) {
        std::fprintf(stderr, "fle-basalt: self-test failed (%d): %s; keeping the ggml decode path\n", rc, msg);
        dlclose(h);
        return;
    }
    a.selftest_ok = true;
    std::fprintf(stderr, "fle-basalt: loaded %s: %s; %s (%s)\n", used.c_str(), a.version(), msg,
                 std::strcmp(std::getenv("FLE_BASALT"), "schatten") == 0 ? "shadow mode: Basalt recomputes every T = 1 step and is compared with FLE, decode stays on ggml" :
                                                                         "replace mode: Basalt computes the decode steps with T = 1 instead of FLE's graph");
    g_api = a;
    g_ptr = &g_api;
}

// FLE_BASALT=1 is acted on once, when libllama is loaded: step S0 has no call site in the model or the context yet
// (that is S2).  Nothing runs when the switch is off.
struct fle_basalt_autoload {
    fle_basalt_autoload() { (void) fle_basalt_get(); }
};
const fle_basalt_autoload g_autoload;

} // namespace

const fle_basalt_api * fle_basalt_get() {
    std::call_once(g_once, load_once);
    return g_ptr;
}

// --recipe sets the recipe's [run.env] while the arguments are parsed, after the autoload above ran: one more load then, if
// FLE_BASALT is on now and the library is not loaded yet.  Called before any decode (no other thread reads g_ptr yet); without
// --recipe nobody calls it, so that start stays as it was.
void fle_basalt_env_changed() {
    (void) fle_basalt_get();   // the autoload has run
    static bool again = false;
    if (g_ptr != nullptr || again || !env_on("FLE_BASALT")) {
        return;
    }
    again = true;
    load_once();
}

#endif // FLE_BASALT_DECODE
