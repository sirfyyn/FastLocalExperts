#include "fle-crash.h"

#include "build-info.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <string>

#if !defined(_WIN32)
#    include <csignal>
#    include <fcntl.h>
#    include <unistd.h>
#    if (defined(__linux__) && defined(__GLIBC__)) || defined(__APPLE__)
#        include <execinfo.h>
#        define FLE_HAVE_BACKTRACE 1
#    endif
extern char ** environ;
#endif

namespace {

char             g_header[16384]; // version, command line, switches: built at install time, only written at a crash
char             g_dir[1024];
char             g_path[1280];
std::atomic_flag g_done = ATOMIC_FLAG_INIT;

#if !defined(_WIN32)

void wr(int fd, const char * s) {
    size_t n = strlen(s);
    while (n > 0) {
        const ssize_t k = write(fd, s, n);
        if (k <= 0) {
            return;
        }
        s += k;
        n -= (size_t) k;
    }
}

void wr_num(int fd, long long v) {
    char buf[32];
    int  i = 31;
    buf[i] = 0;
    const bool neg = v < 0;
    unsigned long long u = neg ? (unsigned long long) (-v) : (unsigned long long) v;
    do {
        buf[--i] = (char) ('0' + u % 10);
        u /= 10;
    } while (u && i > 1);
    if (neg) {
        buf[--i] = '-';
    }
    wr(fd, buf + i);
}

bool dir_writable(const char * d) {
    return d && *d && access(d, W_OK) == 0;
}

void pick_dir() {
    const char * cand[] = { getenv("FLE_CRASH_DIR"), ".", getenv("TMPDIR"), "/tmp" };
    for (const char * c : cand) {
        if (dir_writable(c)) {
            snprintf(g_dir, sizeof(g_dir), "%s", c);
            // an absolute path, so a later chdir does not move it
            if (g_dir[0] != '/') {
                char cwd[900];
                if (getcwd(cwd, sizeof(cwd))) {
                    char tmp[1024];
                    snprintf(tmp, sizeof(tmp), "%s%s%s", cwd, strcmp(c, ".") ? "/" : "", strcmp(c, ".") ? c : "");
                    snprintf(g_dir, sizeof(g_dir), "%s", tmp);
                }
            }
            return;
        }
    }
    g_dir[0] = 0;
}

// writes the report; `what` and `detail` describe the cause. Returns true when a file was written.
void write_report(const char * what, const char * detail) {
    if (g_done.test_and_set()) {
        return; // the abort callback came first, the SIGABRT that follows has nothing new
    }
    char stamp[32] = "unknown";
    {
        const time_t t = time(nullptr);
        struct tm tmv;
        if (localtime_r(&t, &tmv)) {
            strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &tmv);
        }
    }
    snprintf(g_path, sizeof(g_path), "%s/fle-crash-%s.txt", g_dir[0] ? g_dir : ".", stamp);
    const int fd = g_dir[0] ? open(g_path, O_WRONLY | O_CREAT | O_EXCL, 0644) : -1;
    const int out = fd >= 0 ? fd : 2; // no writable folder: the report goes to the terminal
    wr(out, "FLE crash report\n");
    wr(out, "time:         ");
    wr(out, stamp);
    wr(out, " (local)\n");
    wr(out, "cause:        ");
    wr(out, what);
    wr(out, detail);
    wr(out, "\n");
    wr(out, g_header);
    wr(out, "last request: ");
    const long long n = fle_crash_last_prompt_tokens.load(std::memory_order_relaxed);
    if (n < 0) {
        wr(out, "none yet\n");
    } else {
        wr_num(out, n);
        wr(out, " prompt tokens\n");
    }
    wr(out, "backtrace:    (resolve with: addr2line -Cfpe <llama-server> <offsets>)\n");
#if defined(FLE_HAVE_BACKTRACE)
    void * bt[64];
    const int nb = backtrace(bt, 64);
    backtrace_symbols_fd(bt, nb, out);
#else
    wr(out, "(not available on this platform)\n");
#endif
    if (fd >= 0) {
        close(fd);
        wr(2, "\nfle: crash report written to ");
        wr(2, g_path);
        wr(2, "\n");
    }
}

void on_signal(int sig, siginfo_t * info, void *) {
    const char * name = sig == SIGSEGV ? "SIGSEGV (invalid memory access)" : sig == SIGBUS ? "SIGBUS (bus error, e.g. the model file shrank)" :
                        sig == SIGFPE ? "SIGFPE" : sig == SIGILL ? "SIGILL (illegal instruction: binary built for a newer CPU?)" :
                        sig == SIGABRT ? "SIGABRT (abort)" : "signal";
    char addr[64] = "";
    if (info && (sig == SIGSEGV || sig == SIGBUS || sig == SIGFPE || sig == SIGILL)) {
        snprintf(addr, sizeof(addr), " at address %p", info->si_addr);
    }
    write_report(name, addr);
    signal(sig, SIG_DFL);
    raise(sig);
}

#endif // !_WIN32

void on_ggml_abort(const char * msg) {
    fprintf(stderr, "%s\n", msg);
    fflush(stderr);
#if !defined(_WIN32)
    write_report("GGML abort: ", msg);
#endif
}

void on_terminate() {
    std::string what = "unknown exception";
    try {
        if (auto e = std::current_exception()) {
            std::rethrow_exception(e);
        }
    } catch (const std::exception & e) {
        what = e.what();
    } catch (...) {
    }
    fprintf(stderr, "terminate called after an uncaught exception: %s\n", what.c_str());
#if !defined(_WIN32)
    write_report("uncaught exception: ", what.c_str());
#endif
    abort();
}

} // namespace

void fle_crash_install(int argc, char ** argv) {
    // the part of the report that does not change
    {
        std::string h;
        h += std::string("version:       ") + llama_build_info() + " (build " + std::to_string(llama_build_number()) + ", " + llama_build_target() + ")\n";
        h += "command:       ";
        bool hide = false; // the value after a key or token option is not written
        for (int i = 0; i < argc; i++) {
            const std::string a = argv[i];
            std::string       w = hide ? "***" : a;
            if (a.compare(0, 10, "--api-key=") == 0) {
                w = "--api-key=***";
            }
            hide = a == "--api-key" || a == "--hf-token" || a == "-hft" || a == "--api-key-file";
            h += (i ? " " : "") + w;
        }
        h += "\n";
#if !defined(_WIN32)
        std::string sw;
        for (char ** e = environ; e && *e; e++) {
            if (strncmp(*e, "FLE_", 4) == 0 || strncmp(*e, "GGML_", 5) == 0 || strncmp(*e, "LLAMA_", 6) == 0 || strncmp(*e, "CUDA_VISIBLE", 12) == 0) {
                sw += (sw.empty() ? "" : " ") + std::string(*e);
            }
        }
        h += "switches:      " + (sw.empty() ? std::string("none set") : sw) + "\n";
#endif
        snprintf(g_header, sizeof(g_header), "%s", h.c_str());
    }
#if !defined(_WIN32)
    pick_dir();
    if (const char * off = getenv("FLE_CRASH_REPORT")) {
        if (atoi(off) == 0) {
            return;
        }
    }
#    if defined(FLE_HAVE_BACKTRACE)
    { // load the unwinder now, not inside a signal handler
        void * bt[4];
        backtrace(bt, 4);
    }
#    endif
    static char altstack[1 << 16];
    stack_t ss = {};
    ss.ss_sp   = altstack;
    ss.ss_size = sizeof(altstack);
    sigaltstack(&ss, nullptr);
    struct sigaction sa = {};
    sa.sa_sigaction = on_signal;
    sa.sa_flags     = SA_SIGINFO | SA_ONSTACK | SA_RESETHAND;
    sigemptyset(&sa.sa_mask);
    for (int s : { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT }) {
        sigaction(s, &sa, nullptr);
    }
#endif
    ggml_set_abort_callback(on_ggml_abort);
    std::set_terminate(on_terminate);
}
