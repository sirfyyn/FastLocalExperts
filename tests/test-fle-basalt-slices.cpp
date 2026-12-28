// test-fle-basalt-slices: the prompt chain's hyper-connection slices, their walking kernels and the experts' E4M3 rows against the kernels they replace, on synthetic rows.  Loads
// libfle-basalt.so with dlopen and calls fle_basalt_slices_selftest (fle/fle_prompt_slices_selftest.cu).  Needs a GPU, no model.  Only built with FLE_BASALT_DECODE=ON and
// LLAMA_BUILD_TESTS=ON.
//
//   test-fle-basalt-slices [path/to/libfle-basalt.so] [gpu] [rows]        (defaults: next to the executable, gpu 1, 0 = the checks only; from 4096 rows also times)
#include <dlfcn.h>
#include <libgen.h>
#include <limits.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char ** argv) {
    std::string path = "libfle-basalt.so";
    if (argc > 1) {
        path = argv[1];
    } else {
        char self[PATH_MAX];
        const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
        if (n > 0) {
            self[n] = 0;
            path = std::string(dirname(self)) + "/libfle-basalt.so";
        }
    }
    const int gpu  = argc > 2 ? std::atoi(argv[2]) : 1;
    const int rows = argc > 3 ? std::atoi(argv[3]) : 0;

    void * h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (h == nullptr) {
        std::printf("FAIL  dlopen(%s): %s\n", path.c_str(), dlerror());
        return 2;
    }
    auto test = (int (*)(int, int)) dlsym(h, "fle_basalt_slices_selftest");
    if (test == nullptr) {
        std::printf("FAIL  fle_basalt_slices_selftest is not in %s (built without LLAMA_BUILD_TESTS?)\n", path.c_str());
        return 2;
    }
    const int bad = test(gpu, rows);
    std::printf("%s (%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
