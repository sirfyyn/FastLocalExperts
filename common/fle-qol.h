#pragma once

// FLE everyday helpers (docs/fle/QOL.md): --recipe and --port auto. Runs at start-up only.

#include <atomic>
#include <string>
#include <vector>

// --recipe NAME and its companions (--recipe-dir, --recipe-models, --recipe-vram, --recipe-print): the arguments of
// the recipe are put in front of the user's own, so the user's flags win (the last value of a flag wins).
// returns 0: no --recipe on the command line (out unchanged), 1: expanded into out, -1: error (already printed)
// --recipe-print and --recipe list print and exit(0)
int fle_recipe_expand_argv(int argc, char ** argv, std::vector<std::string> & out);

// set by the first Ctrl+C / SIGTERM; the model load polls it to stop early
extern std::atomic<bool> fle_interrupted;

// --port auto: the argument parser turns "auto" into port 0 (the OS picks one); true if the text means that
bool fle_port_is_auto(const std::string & value);
