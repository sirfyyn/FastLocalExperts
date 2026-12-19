#pragma once

// FLE start report: a compact block after the model is loaded instead of the flood of loader lines, repeated warnings
// folded into one line with a count (and a hint where the fix is known), and a load progress bar with the time left.
//
//   fle_startup_begin()          right after the arguments are parsed: installs the log filter
//   fle_startup_load_progress()  from the model load callbacks; draws a bar when stdout and stderr are terminals
//   fle_startup_report()         when the model and context are ready: prints the block and removes the filter
//
// Compaction of the loader lines is on when stderr is a terminal (FLE_COMPACT_LOG=1 forces it on, =0 off, -lv above 3 off);
// folding of repeated warnings is always on. With nothing installed the cost is a null check per log line.

#include <string>

struct common_params;
struct llama_context;

void fle_startup_begin(const common_params & params);
void fle_startup_load_progress(const char * stage, float progress);
void fle_startup_report(const common_params & params, const llama_context * ctx);
