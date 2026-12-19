#pragma once

// FLE status: the extra state of the server for /metrics and for --status-every (see docs/fle/STATUS.md)
// everything here is read when /metrics is scraped or when a status line is due, never in the decode loop

#include "server-common.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct server_fle_device {
    std::string name;  // ggml device name, e.g. CUDA0
    std::string type;  // gpu, cpu, accel
    uint64_t    free  = 0;
    uint64_t    total = 0;
};

struct server_fle_status {
    bool     valid   = false; // false while the model is unloaded (sleeping)
    int      n_slots = 0;

    bool                  has_moe_tgt = false;
    bool                  has_moe_dft = false;
    llama_moe_cache_stats moe_tgt = {};
    llama_moe_cache_stats moe_dft = {};

    uint64_t kv_used  = 0; // cells in use: tokens held by the slots
    uint64_t kv_total = 0; // cells of the context

    std::vector<server_fle_device> devices;
    uint64_t rss_bytes = 0; // resident set of the server process

    uint64_t n_warn  = 0;
    uint64_t n_error = 0;
};

// one sample for the status line
struct server_fle_sample {
    int64_t           t_us = 0;
    server_metrics    m;
    server_fle_status f;
    int               n_busy = 0;
};

// "status: busy 1/1 | decode 238 t/s | draft 0.68 | moe hit 97 % | kv 41 % | vram 25.1/32 GiB"
// rates are over the window between the two samples
static inline std::string server_fle_status_line(const server_fle_sample & a, const server_fle_sample & b) {
    auto d = [](uint64_t x, uint64_t y) { return y >= x ? y - x : (uint64_t) 0; };
    char buf[64];
    std::string s = "status: ";

    s += b.n_busy > 0 ? "busy " : "idle ";
    s += std::to_string(b.n_busy) + "/" + std::to_string(b.f.n_slots);

    // decode speed: tokens per second of decode time in the window (not wall time, so it does not fall when idle)
    const uint64_t dt_tok = d(a.m.predict.count, b.m.predict.count);
    const uint64_t dt_us  = d(a.m.predict.time,  b.m.predict.time);
    if (dt_tok > 0 && dt_us > 0) {
        snprintf(buf, sizeof(buf), " | decode %.0f t/s", dt_tok * 1e6 / dt_us);
    } else {
        snprintf(buf, sizeof(buf), " | decode -");
    }
    s += buf;

    const uint64_t dp_tok = d(a.m.prompt.count, b.m.prompt.count);
    const uint64_t dp_us  = d(a.m.prompt.time,  b.m.prompt.time);
    if (dp_tok > 0 && dp_us > 0) {
        snprintf(buf, sizeof(buf), " | prefill %.0f t/s", dp_tok * 1e6 / dp_us);
        s += buf;
    }

    // draft acceptance: window if there were drafts, else since start
    uint64_t dr = d(a.m.n_draft_tokens, b.m.n_draft_tokens);
    uint64_t ac = d(a.m.n_draft_accepted, b.m.n_draft_accepted);
    if (dr == 0) {
        dr = b.m.n_draft_tokens;
        ac = b.m.n_draft_accepted;
    }
    if (dr > 0) {
        snprintf(buf, sizeof(buf), " | draft %.2f", (double) ac / dr);
        s += buf;
    }

    if (b.f.has_moe_tgt) {
        uint64_t h = d(a.f.moe_tgt.hits, b.f.moe_tgt.hits);
        uint64_t m = d(a.f.moe_tgt.misses, b.f.moe_tgt.misses);
        if (h + m == 0) {
            h = b.f.moe_tgt.hits;
            m = b.f.moe_tgt.misses;
        }
        if (h + m > 0) {
            snprintf(buf, sizeof(buf), " | moe hit %.0f %%", 100.0 * h / (h + m));
            s += buf;
        }
    }

    if (b.f.kv_total > 0) {
        snprintf(buf, sizeof(buf), " | kv %.0f %%", 100.0 * b.f.kv_used / b.f.kv_total);
        s += buf;
    }

    uint64_t vu = 0, vt = 0;
    for (const auto & dev : b.f.devices) {
        if (dev.type == "gpu") {
            vu += dev.total - dev.free;
            vt += dev.total;
        }
    }
    if (vt > 0) {
        snprintf(buf, sizeof(buf), " | vram %.1f/%.0f GiB", vu / 1073741824.0, vt / 1073741824.0);
        s += buf;
    }

    if (b.f.n_warn + b.f.n_error > a.f.n_warn + a.f.n_error) {
        snprintf(buf, sizeof(buf), " | warn %" PRIu64 " err %" PRIu64, b.f.n_warn, b.f.n_error);
        s += buf;
    }

    return s;
}
