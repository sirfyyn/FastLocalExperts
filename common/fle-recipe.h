#pragma once

// FLE recipes: one TOML file per model that says which files to load and how to start the server.
// The format is the one FLE Link reads (docs/RECIPES.md in the flelink repo); the engine understands the part that
// matters for starting: [model], [draft], [mmproj], [[extra]], [run] (context, args, env, [[run.variant]]) and
// [engine] (min_version / max_version are checked by the caller). Everything else (title, note, chat, requires,
// sha256, size) is parsed and ignored. No dependency besides the standard library, so it can be tested alone.

#include <functional>
#include <string>
#include <utility>
#include <vector>

struct fle_recipe_ctx {
    // set by the caller from the command line
    std::string              name;           // recipe id or path (--recipe)
    std::vector<std::string> dirs;           // --recipe-dir (repeatable)
    std::string              models_dir;     // --recipe-models
    int                      vram_gib = -1;  // --recipe-vram, -1: ask vram_fn
    bool                     print    = false;
    std::string              os;             // linux, windows or macos for [[run.variant]] os; empty: this build's system
    // set by the caller from the system
    std::string              exe_dir;
    std::string              env_recipe_dir;     // $FLE_RECIPE_DIR
    std::string              env_models_dir;     // $FLE_MODELS_DIR
    int                      phys_cores = 4;
    int                      ram_gib    = 0;
    std::function<int()>     vram_fn;            // GiB of the largest GPU, 0 if none
};

struct fle_recipe_result {
    std::string id;
    std::string title;
    std::string path;                   // the recipe file
    std::string min_version;            // from [engine]
    std::string max_version;
    std::vector<std::string> args;      // to put in front of the user's own arguments
    std::vector<std::pair<std::string, std::string>> env; // set unless the variable is already set
    std::vector<std::string> notes;     // what was chosen (variant) and which files are missing
    std::vector<std::string> missing;   // model files not found
};

// the system a [[run.variant]] os names, as FLE Link spells it (Rust std::env::consts::OS): linux, windows, macos
std::string fle_recipe_this_os();

// finds and expands the recipe; returns false and sets err when it cannot be used
bool fle_recipe_load(const fle_recipe_ctx & ctx, fle_recipe_result & res, std::string & err);

// the ids of the recipes found in the search path, for --recipe list
std::vector<std::pair<std::string, std::string>> fle_recipe_list(const fle_recipe_ctx & ctx);

// recipe_version_less("v1.5.0", "v1.5.1") compares dotted numbers after an optional leading v
bool fle_version_less(const std::string & a, const std::string & b);
