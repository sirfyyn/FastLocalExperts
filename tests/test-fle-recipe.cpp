// --recipe: the TOML reader, variants, placeholders and the "your flags win" rule (docs/fle/QOL.md)

#include "fle-qol.h"
#include "fle-recipe.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

static const char * RECIPE = R"(
id = "unit"            # comment
title = "Unit \"test\""
[model]
repo = "o/n"
files = [
  "a-00001-of-00002.gguf",   # first part
  "a-00002-of-00002.gguf",
]
[model.sha256]
"a-00001-of-00002.gguf" = "abc"
[draft]
file = "d.gguf"
[[extra]]
key = "ple"
file = "ple.gguf"
[engine]
min_version = "v1.5.0"
[run]
context = 1_000
args = ["-ngl", "auto", "-t", "{physical_cores_up_to_8}", "-md", "{draft}", "--ple", "{extra:ple}", "-ctk", "q8_0"]
env = { A = "1", B = "{extra:ple}" }
[[run.variant]]
vram_gib = 30
context = 2000
args = ["-ctk", "f16"]
env = { C = "3" }
drop_env = ["A"]
[[run.variant]]
vram_gib = 12
args = ["--small"]
)";

// a Tess-v2 recipe in short: Basalt and q8_0 KV on Linux, the Windows fallback only on Windows, a GPU variant
// without os on every system (FLE Link: Recipe::for_machine / apply_variant)
static const char * TESS = R"(
id = "tess"
title = "Tess v2"
name = "Tess v2 35B-A3B"
[model]
repo = "o/t"
files = ["t.gguf"]
[engine]
min_version = "v2.0.0"
[run]
context = 65536
args = ["-ngl", "auto", "-ctk", "q8_0", "-ctv", "q8_0", "-ctkd", "q8_0", "-ctvd", "q8_0", "-b", "1024",
  "--no-spec-draft-backend-sampling", "--temp", "1.0"]
unset_env = ["FLE_PREFILL_LEAN"]
[run.env]
FLE_BASALT = "1"
FLE_BASALT_PDL = "1"
FLE_SAMPLE_TOPK = "1"
[[run.variant]]
os = "windows"
drop_args = ["-ctkd", "-ctvd", "--no-spec-draft-backend-sampling"]
args = ["-ctk", "f16", "-ctv", "f16"]
drop_env = ["FLE_BASALT", "FLE_BASALT_PDL"]
[[run.variant]]
vram_gib = 24
args = ["-b", "4096", "--extra-switch"]
env = { FLE_HC_PF = "1" }
)";

static std::string after(const std::vector<std::string> & v, const std::string & flag) {
    for (size_t i = 0; i + 1 < v.size(); i++) {
        if (v[i] == flag) {
            return v[i + 1];
        }
    }
    return "<none>";
}

static int count(const std::vector<std::string> & v, const std::string & s) {
    int n = 0;
    for (const auto & x : v) {
        n += x == s;
    }
    return n;
}

static bool has(const std::vector<std::string> & v, const std::string & s) {
    for (const auto & x : v) {
        if (x == s) {
            return true;
        }
    }
    return false;
}

static std::string env_of(const fle_recipe_result & r, const std::string & k) {
    for (const auto & e : r.env) {
        if (e.first == k) {
            return e.second;
        }
    }
    return "<unset>";
}

int main() {
    {
        std::ofstream f("fle-unit.recipe.toml");
        f << RECIPE;
    }

    fle_recipe_ctx ctx;
    ctx.name       = "fle-unit.recipe.toml";
    ctx.models_dir = "/m";
    ctx.phys_cores = 16;
    ctx.ram_gib    = 128;
    fle_recipe_result r;
    std::string err;

    ctx.vram_gib = 8; // no variant
    assert(fle_recipe_load(ctx, r, err));
    assert(r.id == "unit");
    assert(r.min_version == "v1.5.0");
    assert(r.args[0] == "-m" && r.args[1] == "/m/a-00001-of-00002.gguf");
    assert(r.args[2] == "-c" && r.args[3] == "1000"); // 1_000
    assert(has(r.args, "8"));                            // {physical_cores_up_to_8}
    assert(has(r.args, "/m/d.gguf") && has(r.args, "/m/ple.gguf"));
    assert(env_of(r, "A") == "1" && env_of(r, "B") == "/m/ple.gguf" && env_of(r, "C") == "<unset>");
    assert(r.missing.size() == 4); // nothing exists under /m

    ctx.vram_gib = 24; // the 12 GiB variant: appended, the context stays
    r = fle_recipe_result();
    assert(fle_recipe_load(ctx, r, err));
    assert(has(r.args, "--small") && r.args[3] == "1000");

    ctx.vram_gib = 32; // the 30 GiB variant: its context and args, env merged, drop_env applied
    r = fle_recipe_result();
    assert(fle_recipe_load(ctx, r, err));
    assert(r.args[3] == "2000" && !has(r.args, "--small"));
    assert(r.args[r.args.size() - 1] == "f16" && r.args[r.args.size() - 2] == "-ctk"); // -ctk was last: replaced in place
    assert(count(r.args, "-ctk") == 1 && !has(r.args, "q8_0"));
    assert(env_of(r, "A") == "<unset>" && env_of(r, "C") == "3");

    // FLE Link keeps the files of each repository in <models folder>/<owner>__<name>/
    {
        namespace fs = std::filesystem;
        fs::create_directories("fle-unit-models/o__n/sub");
        for (const char * n : { "a-00001-of-00002.gguf", "a-00002-of-00002.gguf", "d.gguf", "ple.gguf" }) {
            std::ofstream(fs::path("fle-unit-models/o__n") / n) << "x";
        }
        fle_recipe_ctx fc = ctx;
        fc.models_dir = "fle-unit-models";
        r = fle_recipe_result();
        assert(fle_recipe_load(fc, r, err));
        assert(r.missing.empty() && r.args[1] == "fle-unit-models/o__n/a-00001-of-00002.gguf");
        assert(has(r.args, "fle-unit-models/o__n/d.gguf"));
        for (const char * n : { "a-00001-of-00002.gguf", "a-00002-of-00002.gguf", "d.gguf", "ple.gguf", "sub" }) {
            fs::remove(fs::path("fle-unit-models/o__n") / n);
        }
        fs::remove("fle-unit-models/o__n");
        fs::remove("fle-unit-models");
    }

    // [[run.variant]] with os: applied only on that system, after the best variant without os (as FLE Link does)
    {
        std::ofstream f("fle-unit-tess.toml");
        f << TESS;
    }
    fle_recipe_ctx tc;
    tc.name       = "fle-unit-tess.toml";
    tc.models_dir = "/m";

    tc.os       = "linux"; // a Linux start keeps Basalt and q8_0 KV; the 24 GiB variant applies
    tc.vram_gib = 32;
    r = fle_recipe_result();
    assert(fle_recipe_load(tc, r, err));
    assert(env_of(r, "FLE_BASALT") == "1" && env_of(r, "FLE_BASALT_PDL") == "1" && env_of(r, "FLE_SAMPLE_TOPK") == "1");
    assert(env_of(r, "FLE_HC_PF") == "1");
    assert(after(r.args, "-ctk") == "q8_0" && after(r.args, "-ctv") == "q8_0" && !has(r.args, "f16"));
    assert(after(r.args, "-ctkd") == "q8_0" && has(r.args, "--no-spec-draft-backend-sampling"));
    assert(after(r.args, "-b") == "4096" && count(r.args, "-b") == 1 && has(r.args, "--extra-switch")); // value in place
    assert(after(r.args, "--temp") == "1.0");
    assert(r.notes.size() >= 1 && r.notes[0].find(">= 24 GiB") != std::string::npos);

    tc.vram_gib = 16; // no GPU variant reaches 16 GiB, Linux: the recipe as written
    r = fle_recipe_result();
    assert(fle_recipe_load(tc, r, err));
    assert(env_of(r, "FLE_BASALT") == "1" && after(r.args, "-ctk") == "q8_0" && after(r.args, "-b") == "1024");
    assert(env_of(r, "FLE_HC_PF") == "<unset>" && !has(r.args, "--extra-switch"));

    tc.os = "macos"; // another system than the variant names: untouched
    r = fle_recipe_result();
    assert(fle_recipe_load(tc, r, err));
    assert(env_of(r, "FLE_BASALT") == "1" && after(r.args, "-ctk") == "q8_0" && has(r.args, "-ctkd"));

    tc.os       = "windows"; // the Windows variant only on Windows: Basalt off, f16 KV in place, draft KV flags gone
    tc.vram_gib = 32;
    r = fle_recipe_result();
    assert(fle_recipe_load(tc, r, err));
    assert(env_of(r, "FLE_BASALT") == "<unset>" && env_of(r, "FLE_BASALT_PDL") == "<unset>");
    assert(env_of(r, "FLE_SAMPLE_TOPK") == "1" && env_of(r, "FLE_HC_PF") == "1"); // the GPU variant first, then the os one
    assert(after(r.args, "-ctk") == "f16" && after(r.args, "-ctv") == "f16" && count(r.args, "-ctk") == 1);
    assert(!has(r.args, "-ctkd") && !has(r.args, "-ctvd") && !has(r.args, "--no-spec-draft-backend-sampling"));
    assert(count(r.args, "q8_0") == 0 && after(r.args, "--temp") == "1.0" && after(r.args, "-b") == "4096");

    tc.os = ""; // empty: the system of this build
    r = fle_recipe_result();
    assert(fle_recipe_load(tc, r, err));
#if defined(_WIN32)
    assert(env_of(r, "FLE_BASALT") == "<unset>");
#else
    assert(env_of(r, "FLE_BASALT") == "1" && after(r.args, "-ctk") == "q8_0");
#endif
    assert(fle_recipe_this_os() == "linux" || fle_recipe_this_os() == "windows" || fle_recipe_this_os() == "macos" ||
           fle_recipe_this_os() == "other");
    remove("fle-unit-tess.toml");

    // syntax errors name the line
    {
        std::ofstream f("fle-unit-bad.toml");
        f << "id = \"x\"\n[model]\nfiles = [\"a\"\nbroken\n";
    }
    ctx.name = "fle-unit-bad.toml";
    r = fle_recipe_result();
    assert(!fle_recipe_load(ctx, r, err) && err.find("line") != std::string::npos);

    ctx.name = "does-not-exist";
    assert(!fle_recipe_load(ctx, r, err) && err.find("not found") != std::string::npos);

    assert(fle_version_less("v1.5.0", "v1.5.1"));
    assert(!fle_version_less("v1.5.1", "v1.5.1"));
    assert(fle_version_less("v1.9.0", "v1.10.0"));
    assert(!fle_version_less("v2.0", "v1.10.3"));

    assert(fle_port_is_auto("auto") && !fle_port_is_auto("8080"));

    // --recipe on the command line: the user's flags come last and replace the recipe's
    {
        for (const char * n : { "a-00001-of-00002.gguf", "a-00002-of-00002.gguf", "d.gguf", "ple.gguf" }) {
            std::ofstream(n) << "x";
        }
        std::vector<std::string> a = { "llama-server", "--recipe", "fle-unit.recipe.toml", "--recipe-models", ".", "--recipe-vram", "8",
                                       "-c", "999", "--ctx-size=5", "-ctk", "q4_0", "--port", "auto" };
        std::vector<char *> argv;
        for (auto & x : a) {
            argv.push_back(x.data());
        }
        std::vector<std::string> out;
        assert(fle_recipe_expand_argv((int) argv.size(), argv.data(), out) == 1);
        assert(out[0] == "llama-server" && out[1] == "-m");
        assert(!has(out, "1000") && !has(out, "q8_0")); // dropped: the user sets -c and -ctk
        assert(has(out, "999") && has(out, "--ctx-size=5") && has(out, "q4_0") && has(out, "auto"));
        assert(!has(out, "--recipe") && !has(out, "--recipe-models"));
        assert(has(out, "-ngl")); // what the user did not touch stays
        assert(out.back() == "auto");
        for (const char * n : { "a-00001-of-00002.gguf", "a-00002-of-00002.gguf", "d.gguf", "ple.gguf" }) {
            remove(n);
        }
    }

    remove("fle-unit.recipe.toml");
    remove("fle-unit-bad.toml");
    printf("test-fle-recipe: ok\n");
    return 0;
}
