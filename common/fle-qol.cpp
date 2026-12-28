#include "fle-qol.h"

#include "build-info.h"
#include "common.h"
#include "fle-recipe.h"
#include "sampling.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#if defined(_WIN32)
#  include <windows.h>
#else
#  include <unistd.h>
#  if defined(__APPLE__)
#    include <mach-o/dyld.h>
#  endif
#endif

static std::atomic<bool> fle_interrupted{false};

void fle_set_interrupted() { fle_interrupted.store(true); }
bool fle_is_interrupted() { return fle_interrupted.load(std::memory_order_relaxed); }

// ---------------------------------------------------------------------------------------------------------------------
// --recipe
// ---------------------------------------------------------------------------------------------------------------------

static std::string fle_exe_dir() {
#if defined(__linux__)
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = 0;
        std::string s = buf;
        const size_t i = s.find_last_of('/');
        return i == std::string::npos ? "" : s.substr(0, i);
    }
#elif defined(__APPLE__)
    char buf[4096];
    uint32_t sz = sizeof(buf);
    if (_NSGetExecutablePath(buf, &sz) == 0) {
        std::string s = buf;
        const size_t i = s.find_last_of('/');
        return i == std::string::npos ? "" : s.substr(0, i);
    }
#elif defined(_WIN32)
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        std::string s(buf, n);
        const size_t i = s.find_last_of("\\/");
        return i == std::string::npos ? "" : s.substr(0, i);
    }
#endif
    return "";
}

static void fle_setenv_keep(const std::string & name, const std::string & value) {
#if defined(_WIN32)
    if (std::getenv(name.c_str()) == nullptr) {
        _putenv_s(name.c_str(), value.c_str());
    }
#else
    setenv(name.c_str(), value.c_str(), 0); // 0: a variable the user set stays
#endif
}

static int fle_gpu_vram_gib() {
    ggml_backend_load_all();
    size_t best = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        best = (std::max)(best, total);
    }
    return (int) (best / (1024ull * 1024 * 1024));
}

static int fle_ram_gib() {
#if defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (int) (st.ullTotalPhys / (1024ull * 1024 * 1024)) : 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long psz   = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && psz > 0 ? (int) ((unsigned long long) pages * psz / (1024ull * 1024 * 1024)) : 0;
#endif
}

static std::string fle_getenv(const char * name) {
    const char * v = std::getenv(name);
    return v ? v : "";
}


// the spelling a flag has in the parser, so "-c" and "--ctx-size" count as the same
static std::string fle_flag_key(const std::string & a) {
    static const char * const groups[][4] = {
        { "-c", "--ctx-size", nullptr, nullptr }, { "-ub", "--ubatch-size", nullptr, nullptr }, { "-b", "--batch-size", nullptr, nullptr },
        { "-ngl", "--gpu-layers", "--n-gpu-layers", nullptr }, { "-t", "--threads", nullptr, nullptr }, { "-np", "--parallel", nullptr, nullptr },
        { "-m", "--model", nullptr, nullptr }, { "-fa", "--flash-attn", nullptr, nullptr }, { "-ctk", "--cache-type-k", nullptr, nullptr },
        { "-ctv", "--cache-type-v", nullptr, nullptr }, { "-md", "--model-draft", nullptr, nullptr }, { "-mm", "--mmproj", nullptr, nullptr },
        { "-fit", "--fit", nullptr, nullptr }, { "-fitt", "--fit-target", nullptr, nullptr }, { "-ngld", "--gpu-layers-draft", "--n-gpu-layers-draft", nullptr },
    };
    std::string f = a.substr(0, a.find('='));
    for (const auto & g : groups) {
        for (const char * n : g) {
            if (n && f == n) {
                return g[0];
            }
        }
    }
    return f;
}

static bool fle_is_flag(const std::string & a) {
    if (a.size() < 2 || a[0] != '-') {
        return false;
    }
    return !(std::isdigit((unsigned char) a[1]) || a[1] == '.'); // "-1" is a value
}

// removes from the recipe's arguments every flag (with its value) that the user sets as well, or that the recipe sets again later;
// the parser would use the last value anyway, but it warns about a flag given twice
static std::vector<std::string> fle_drop_overridden(const std::vector<std::string> & recipe, const std::vector<std::string> & user) {
    std::vector<std::string> user_keys;
    for (const auto & a : user) {
        if (fle_is_flag(a)) {
            user_keys.push_back(fle_flag_key(a));
        }
    }
    // flags that take a value in the recipe: the next token that is not a flag
    struct item { std::string key; size_t begin, end; };
    std::vector<item> items;
    for (size_t i = 0; i < recipe.size(); ) {
        if (!fle_is_flag(recipe[i])) {
            items.push_back({ "", i, i + 1 }); // a stray value: keep
            i++;
            continue;
        }
        size_t j = i + 1;
        while (j < recipe.size() && !fle_is_flag(recipe[j])) {
            j++;
        }
        items.push_back({ fle_flag_key(recipe[i]), i, j });
        i = j;
    }
    std::vector<std::string> out;
    for (size_t k = 0; k < items.size(); k++) {
        const auto & it = items[k];
        bool drop = false;
        if (!it.key.empty()) {
            drop = std::find(user_keys.begin(), user_keys.end(), it.key) != user_keys.end();
            for (size_t m = k + 1; !drop && m < items.size(); m++) {
                drop = items[m].key == it.key;
            }
        }
        if (!drop) {
            out.insert(out.end(), recipe.begin() + it.begin, recipe.begin() + it.end);
        }
    }
    return out;
}

int fle_recipe_expand_argv(int argc, char ** argv, std::vector<std::string> & out) {
    fle_recipe_ctx ctx;
    std::vector<std::string> rest;
    bool have = false;

    auto takes = [&](const std::string & a, const char * name, std::string & dst, int & i) {
        const std::string n = name;
        if (a == n) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s needs a value\n", name);
                dst = "";
                return -1;
            }
            dst = argv[++i];
            return 1;
        }
        if (a.compare(0, n.size() + 1, n + "=") == 0) {
            dst = a.substr(n.size() + 1);
            return 1;
        }
        return 0;
    };

    if (argc > 0) {
        rest.push_back(argv[0]);
    }
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        std::string v;
        int r;
        if ((r = takes(a, "--recipe", v, i)) != 0) {
            if (r < 0) return -1;
            ctx.name = v;
            have = true;
        } else if ((r = takes(a, "--recipe-dir", v, i)) != 0) {
            if (r < 0) return -1;
            ctx.dirs.push_back(v);
        } else if ((r = takes(a, "--recipe-models", v, i)) != 0) {
            if (r < 0) return -1;
            ctx.models_dir = v;
        } else if ((r = takes(a, "--recipe-vram", v, i)) != 0) {
            if (r < 0) return -1;
            ctx.vram_gib = std::atoi(v.c_str());
        } else if (a == "--recipe-print") {
            ctx.print = true;
        } else {
            rest.push_back(a);
        }
    }
    if (!have) {
        return 0;
    }

    ctx.exe_dir        = fle_exe_dir();
    ctx.env_recipe_dir = fle_getenv("FLE_RECIPE_DIR");
    ctx.env_models_dir = fle_getenv("FLE_MODELS_DIR");
    ctx.phys_cores     = (std::max)(1, (int) common_cpu_get_num_physical_cores());
    ctx.ram_gib        = fle_ram_gib();
    ctx.vram_fn        = fle_gpu_vram_gib;

    if (ctx.name == "list") {
        const auto l = fle_recipe_list(ctx);
        if (l.empty()) {
            printf("no recipes found (--recipe-dir DIR or $FLE_RECIPE_DIR name a folder; a release carries recipes/ next to the binary)\n");
        }
        for (const auto & r : l) {
            printf("%-32s %s\n", r.first.c_str(), r.second.c_str());
        }
        exit(0);
    }

    fle_recipe_result res;
    std::string err;
    if (!fle_recipe_load(ctx, res, err)) {
        fprintf(stderr, "error: %s\n", err.c_str());
        return -1;
    }

    const std::vector<std::string> user_args(rest.begin() + (rest.empty() ? 0 : 1), rest.end());
    const auto recipe_args = fle_drop_overridden(res.args, user_args);

    if (ctx.print) {
        printf("# recipe %s (%s)\n", res.id.c_str(), res.path.c_str());
        if (!res.min_version.empty()) {
            printf("# needs engine %s or newer; this build: %s\n", res.min_version.c_str(), llama_build_info());
        }
        for (const auto & n : res.notes) {
            printf("# %s\n", n.c_str());
        }
        for (const auto & m : res.missing) {
            printf("# missing: %s\n", m.c_str());
        }
        for (const auto & e : res.env) {
            printf("%s=%s \\\n", e.first.c_str(), e.second.c_str());
        }
        printf("%s", argv[0]);
        std::vector<std::string> all = recipe_args;
        all.insert(all.end(), user_args.begin(), user_args.end());
        for (const auto & a : all) {
            const bool plain = a.find_first_of(" \t\"'$&;|<>*?()") == std::string::npos;
            printf(plain ? " %s" : " '%s'", a.c_str());
        }
        printf("\n");
        exit(0);
    }

    if (!res.missing.empty()) {
        fprintf(stderr, "error: recipe '%s' needs files that are not here:\n", res.id.c_str());
        for (const auto & m : res.missing) {
            fprintf(stderr, "  %s\n", m.c_str());
        }
        fprintf(stderr, "put them in the models folder (--recipe-models DIR or $FLE_MODELS_DIR; looked in the folder, in <repo>/ and <owner>__<name>/ below it,\n"
                        "and next to the recipe), or download them first (see the model page in the recipe); --recipe-print shows the command line\n");
        return -1;
    }

    for (const auto & e : res.env) {
        fle_setenv_keep(e.first, e.second);
    }
    fle_setenv_keep("FLE_RECIPE_ACTIVE", res.id); // shown in the start report

    out.clear();
    out.push_back(rest.empty() ? std::string("llama-server") : rest[0]);
    out.insert(out.end(), recipe_args.begin(), recipe_args.end());
    out.insert(out.end(), user_args.begin(), user_args.end());

    fprintf(stderr, "recipe %s (%s)\n", res.id.c_str(), res.path.c_str());
    for (const auto & n : res.notes) {
        fprintf(stderr, "  %s\n", n.c_str());
    }
    // [run.env] is set only now, after the libraries were loaded: what they read at load time is read again (FLE_BASALT loads
    // Basalt here, FLE_SAMPLE_ZEIT; FLE_RUNDEN_ZEIT in the server after the parse). Without --recipe none of this runs.
    llama_fle_env_changed();
    common_fle_sample_zeit_env_changed();
    return 1;
}

bool fle_port_is_auto(const std::string & value) {
    return value == "auto";
}

