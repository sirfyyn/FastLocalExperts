#pragma once

// FLE crash report: on GGML_ABORT / GGML_ASSERT, an uncaught exception or a fatal signal a file fle-crash-<time>.txt is written
// (version, command line, FLE switches, length of the last request, backtrace) and one line with its path goes to the terminal.
//
// The folder is, in order: $FLE_CRASH_DIR, the working directory, $TMPDIR or /tmp (the first one that is writable).
// ggml's own gdb call at an abort is off (it dumped gdb output with Python errors from ~/.gdbinit into the log);
// GGML_BACKTRACE_GDB=1 turns it back on. Cost when nothing crashes: none (one atomic store per request for the length).

#include <atomic>
#include <cstdint>

// the prompt length (tokens) of the request that was started last, -1 until there was one
inline std::atomic<int64_t> fle_crash_last_prompt_tokens{ -1 };

inline void fle_crash_note_request(int64_t n_prompt_tokens) {
    fle_crash_last_prompt_tokens.store(n_prompt_tokens, std::memory_order_relaxed);
}

// call once after the arguments are parsed
void fle_crash_install(int argc, char ** argv);
