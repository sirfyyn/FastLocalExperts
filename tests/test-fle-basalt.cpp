// test-fle-basalt: loads libfle-basalt.so with dlopen, checks the C interface and runs fle_basalt_selftest()
// (one real Basalt kernel on the GPU).  Only built with FLE_BASALT_DECODE=ON.
//
//   test-fle-basalt [path/to/libfle-basalt.so] [gpu]        (defaults: next to the executable, gpu 1)
#include "fle_basalt.h"

#include <dlfcn.h>
#include <libgen.h>
#include <limits.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++g_fail; std::printf("FAIL  "); std::printf(__VA_ARGS__); std::printf("\n"); } \
                              else { std::printf("ok    "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

template <typename F> static F sym(void* h, const char* name) {
    F f = (F) dlsym(h, name);
    if (f == nullptr) { ++g_fail; std::printf("FAIL  symbol %s missing\n", name); }
    return f;
}

int main(int argc, char** argv) {
    std::string path;
    if (argc > 1) {
        path = argv[1];
    } else {
        char self[PATH_MAX];
        const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
        if (n > 0) { self[n] = 0; path = std::string(dirname(self)) + "/libfle-basalt.so"; }
        else path = "libfle-basalt.so";
    }
    const int gpu = argc > 2 ? std::atoi(argv[2]) : 1;

    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) { std::printf("FAIL  dlopen(%s): %s\n", path.c_str(), dlerror()); return 2; }
    std::printf("ok    dlopen(%s)\n", path.c_str());

    auto api   = sym<fle_basalt_api_version_t>(h, "fle_basalt_api_version");
    auto ver   = sym<fle_basalt_version_t>(h, "fle_basalt_version");
    auto st    = sym<fle_basalt_selftest_t>(h, "fle_basalt_selftest");
    auto init  = sym<fle_basalt_init_t>(h, "fle_basalt_init");
    auto shut  = sym<fle_basalt_shutdown_t>(h, "fle_basalt_shutdown");
    auto win   = sym<fle_basalt_window_t>(h, "fle_basalt_window");
    auto commit = sym<fle_basalt_commit_t>(h, "fle_basalt_commit");
    auto inval = sym<fle_basalt_invalidate_t>(h, "fle_basalt_invalidate");
    if (!api || !ver || !st || !init || !shut || !win || !commit || !inval) return 2;

    CHECK(api() == FLE_BASALT_API_VERSION, "api version %d", api());
    std::printf("      %s\n", ver());

    char msg[256] = {0};
    const int rc = st(gpu, msg, sizeof(msg));
    CHECK(rc == FLE_BASALT_OK, "selftest gpu %d rc=%d: %s", gpu, rc, msg);

    fle_basalt_hparams hp = {2048, 16, 32, 128, 512, 256, 40, 256, 8};
    fle_basalt_ctx* ctx = nullptr;
    CHECK(init(&hp, nullptr, 4096, gpu, &ctx) == FLE_BASALT_OK && ctx != nullptr, "init with the A3B geometry");
    fle_basalt_hparams bad = hp;
    bad.n_embd = 2560;   // Flash-Next
    fle_basalt_ctx* ctx2 = nullptr;
    CHECK(init(&bad, nullptr, 4096, gpu, &ctx2) == FLE_BASALT_E_SHAPE && ctx2 == nullptr, "init refuses a Flash-Next geometry");
    fle_basalt_window_args wa = {};
    CHECK(win(ctx, &wa) == FLE_BASALT_E_NOT_IMPL, "window is a stub (E_NOT_IMPL)");
    CHECK(commit(ctx, 1) == FLE_BASALT_E_NOT_IMPL, "commit is a stub (E_NOT_IMPL)");
    CHECK(inval(ctx, 0) == FLE_BASALT_OK, "invalidate ok");
    shut(ctx);

    dlclose(h);
    std::printf("%s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
