#pragma once

// FLE: pinned context checkpoint at the prefix boundary (switch FLE_CKPT_PRAEFIX, default ON since v1.5.1).
//
// Problem: hybrid/recurrent models (Qwen3.x, Katy and Kate with Gated DeltaNet) cannot roll their state back with
// seq_rm. If a long prompt diverges late from the slot contents, only a checkpoint BEFORE the divergence helps.
// The checkpoints live in a ring (--ctx-checkpoints), and the oldest one, i.e. exactly the one at the end of the
// byte-identical system/tools messages, is evicted first. Result: "forcing full prompt re-processing". With an
// agent that compacts its history, the first turn after each compaction recomputed the whole prompt (measured:
// 61,540 tokens, of which 18,198 were the unchanged system prompt).
//
// Solution: the boundary comes from the message spans (common_chat_msg_spans) the server already derives from the
// chat-template delimiters: end of the leading run of system spans = start of the first non-system message (Qwen
// puts the tool list into the system message). A checkpoint is created there once and pinned
// (common_prompt_checkpoint::fle_pinned): the ring does not evict it and it does not count against
// --ctx-checkpoints (ring = n_ctx_checkpoints + pinned).
//
// Cost: the state lives in host RAM (llama_state_seq_get_data), not in VRAM. One checkpoint per slot.
// Switched off: praefix_grenze() returns -1, n_angeheftet() 0, opfer() = begin(); no other overhead.
//
// The function names are German (praefix_grenze = prefix boundary, n_angeheftet = number pinned, opfer = victim,
// laden = load) and kept as in the production build.

#include "chat.h"
#include "common.h"
#include "fle-defaults.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <system_error>
#include <thread>
#include <vector>

// exported by libllama, defined in src/models/qwen4exp.cpp.
// FLE_CKPT_ASYNC (default 1): llama_state_seq_get_data_ext() into page-locked memory while the device goes on computing. 0 = not done, use the function above; else the bytes are
// complete after llama_fle_state_wait(), which any thread may call. The library itself waits before anything changes the state that is being copied.
extern "C" LLAMA_API size_t llama_fle_state_seq_get_async(struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags);
extern "C" LLAMA_API void   llama_fle_state_wait(void);

// exported by libllama, defined in src/llama-context.cpp.
// FLE_PROMPT_SCHNITTFREI: checkpoints inside a prompt batch. bereit() = 1: Basalt will read a prompt batch of the sequence from n_past on and can save the recurrent state after given
// token counts ("Marken") while it does; bytes = size of such a state, row_bytes = size of an h_nextn row. llama_fle_marken() names them before the decode, each with page-locked
// memory; wait(user, i) is called before dst[i] is written. llama_fle_marke(): the bytes of state i, 0 = not saved, those rows were read another way. The bytes are the ones of
// llama_state_seq_get_data_ext(PARTIAL_ONLY). llama_fle_state_small(): the same for the draft context, whose recurrent memory has no layers.
extern "C" LLAMA_API int32_t llama_fle_marken_bereit(struct llama_context * ctx, llama_seq_id seq_id, llama_pos n_past, size_t * bytes, size_t * row_bytes);
extern "C" LLAMA_API void    llama_fle_marken(struct llama_context * ctx, llama_seq_id seq_id, int32_t n, const llama_pos * n_tokens, uint8_t * const * dst, size_t size,
                                              void (*wait)(void * user, int32_t i), void * user);
extern "C" LLAMA_API size_t  llama_fle_marke(const struct llama_context * ctx, int32_t i);
extern "C" LLAMA_API size_t  llama_fle_state_small(struct llama_context * ctx, llama_seq_id seq_id, llama_pos n_tokens, uint8_t * dst, size_t size);

// exported by libllama, defined in src/llama-context.cpp: before the contexts and the model are freed while the server goes on (sleep): Basalt's device memory is given back, the next
// context starts it anew
extern "C" LLAMA_API void llama_fle_basalt_ende(void);

namespace fle_ckpt {

inline bool praefix_an() {
    static const bool an = fle_default_on("FLE_CKPT_PRAEFIX");
    return an;
}

// shorter prefixes are not worth a checkpoint (e.g. only BOS before the first message)
inline int64_t praefix_min() {
    static const int64_t n = [] {
        const char * e = getenv("FLE_CKPT_PRAEFIX_MIN");
        return (int64_t) (e ? std::max(1, atoi(e)) : 4096);  // v1.5.1: 4096 as in the Kate recipe (was 256)
    }();
    return n;
}

// token index of the end of the leading system messages that do NOT have a pinned checkpoint yet;
// -1 = off, not determinable (no spans, e.g. /completion without chat template), too short or already there.
template <typename L>
inline int64_t praefix_grenze(const common_chat_msg_spans & spans, int64_t n_tokens, const L & ckpts) {
    if (!praefix_an()) {
        return -1;
    }
    for (const auto & s : spans.spans) {
        if (s.role == COMMON_CHAT_ROLE_SYSTEM) {
            continue;
        }
        const int64_t pos = (int64_t) s.pos;
        if (pos < praefix_min() || pos >= n_tokens) {
            return -1;
        }
        for (const auto & c : ckpts) {
            if (c->fle_pinned && c->n_tokens == pos) {
                return -1;
            }
        }
        return pos;
    }
    return -1;
}

template <typename L>
inline int n_angeheftet(const L & ckpts) {
    int n = 0;
    if (praefix_an()) {
        for (const auto & c : ckpts) {
            n += c->fle_pinned ? 1 : 0;
        }
    }
    return n;
}

// oldest checkpoint that is NOT pinned (the one to evict); if there is none: begin()
template <typename L>
inline typename L::iterator opfer(L & ckpts) {
    for (auto it = ckpts.begin(); it != ckpts.end(); ++it) {
        if (!(*it)->fle_pinned) {
            return it;
        }
    }
    return ckpts.begin();
}

// --- FLE_CACHE_LOAD_PIN (default ON since v1.5.1): load from the RAM prompt cache despite a small f_keep ---
//
// server_prompt_cache::load skips stored prompts with f_keep = LCP/length < 0.25 ("don't trash large prompts").
// A stored 112k prompt that shares only 18k tokens with the new one (f_keep ~ 0.16) therefore never came back, and
// with hybrid models the slot recomputed everything ("forcing full prompt re-processing").
// load() restores the WHOLE stored state including its checkpoint list; the recurrence cannot be rolled back to the
// LCP position afterwards, but it can be rolled back to a checkpoint. So a prompt is only loaded if it has a pinned
// prefix checkpoint (fle_pinned) with n_tokens <= LCP that is at least FLE_CACHE_LOAD_MIN_TOKENS (default 4096) large.
// Switched off: laden_an() is a static bool check.

inline bool laden_an() {
    static const bool an = fle_default_on("FLE_CACHE_LOAD_PIN");
    return an;
}

inline int64_t laden_min() {
    static const int64_t n = [] {
        const char * e = getenv("FLE_CACHE_LOAD_MIN_TOKENS");
        return (int64_t) (e ? std::max(1, atoi(e)) : 4096);
    }();
    return n;
}

// true: the stored prompt with common length lcp is a candidate despite f_keep < 0.25
template <typename L>
inline bool laden_pin_ok(const L & ckpts, int64_t lcp) {
    if (!laden_an() || lcp < laden_min()) {
        return false;
    }
    // the saving is the position of the pin (the slot continues there), not the LCP: the pin itself must be large enough
    for (const auto & c : ckpts) {
        if (c->fle_pinned && c->n_tokens >= laden_min() && c->n_tokens <= lcp) {
            return true;
        }
    }
    return false;
}

// --- reading prompts with Basalt (FLE_BASALT=1, FLE_BASALT_PROMPT=2): warm-up, cuts, checkpoint copies ---
//
// All switches are read at their first use, not at library load: --recipe sets [run.env] after that.

// Basalt is asked to read the prompts. It can still decline (another model, a build without it), llama_fle_basalt_owns() tells after a decode.
inline bool basalt_prompt() {
    static const bool an = [] {
        const char * b = getenv("FLE_BASALT");
        const char * p = getenv("FLE_BASALT_PROMPT");
        return b != nullptr && strcmp(b, "1") == 0 && p != nullptr && strcmp(p, "2") == 0;
    }();
    return an;
}

// FLE_PROMPT_ZEIT=1: one line per prompt with the time outside the decode calls
inline bool zeit_an() {
    static const bool an = [] {
        const char * e = getenv("FLE_PROMPT_ZEIT");
        return e != nullptr && strcmp(e, "0") != 0;
    }();
    return an;
}

struct prompt_zeit {
    int32_t n_batch = 0; // batches the prompt was read in
    int32_t n_ckpt  = 0; // checkpoints created
    int32_t n_last  = 0; // rows of the last batch
    size_t  bytes   = 0; // size of the checkpoints
    int64_t us_ckpt = 0; // time spent in create_checkpoint()
    int64_t t_last  = 0; // the last batch was started
    int64_t t_dec   = 0; // the last batch was decoded
};

// FLE_PROMPT_WARM (default 1): see server_context_impl::fle_prompt_warm()
inline bool warm_an() {
    static const bool an = [] {
        const char * e = getenv("FLE_PROMPT_WARM");
        return e == nullptr || strcmp(e, "0") != 0;
    }();
    return an;
}

// the warm-up prompt, repeated as often as needed: ordinary text, so the experts and the n-gram rows are ordinary ones
inline const char * warm_text() {
    return "The harbour town wakes before the sun. Fishing boats return with the tide, gulls circle above the pier, and the baker "
           "opens the shutters of his shop. By eight o'clock the market is full: apples from the valley, cheese from the hills, "
           "bread that is still warm. A teacher explains to her class why the moon changes its shape, and what the tides have to "
           "do with it.\n\n"
           "def moving_average(values, window):\n    total = 0.0\n    result = []\n    for i, value in enumerate(values):\n"
           "        total += value\n        if i >= window:\n            total -= values[i - window]\n"
           "        result.append(total / min(i + 1, window))\n    return result\n\n"
           "{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/main.cpp\", \"first_line\": 120, \"last_line\": 180}}\n\n"
           "1. Check whether the tests pass. 2. Find the function that writes the report. 3. Change the date format to "
           "2024-05-17 and run the tests again. The result is 3.14 * 12 = 37.68, rounded to two digits.\n\n";
}

// FLE_PROMPT_CUTS (default 1): where a prompt that Basalt reads is cut into batches. Every cut costs a library call (about 28 ms on an
// RTX PRO 4500), a checkpoint only needs the start of SOME batch. 0 = the cuts as without Basalt.
//  - end of the system messages (FLE_CKPT_PRAEFIX) and start of the last user message: kept, the next turn may diverge there
//  - other user messages: no cut, the start of a full batch at least --checkpoint-min-step after the last checkpoint serves instead
//  - min(n_batch, 4 + n_ubatch) before the end: only if no user message starts later. The number of batches is the same then, and otherwise
//    the start of the last user message is the closer checkpoint
//  - 4 before the end: kept, unless at most schnitt_rest rows follow the checkpoint at the start of the batch
//  - no cut in the first 512 rows: reading them again costs less than the call. 2 = not before FLE_CKPT_PRAEFIX_MIN (4096), faster on the
//    first prompt with a short system message, slower on every new chat with the same one
inline int schnitte() {
    static const int n = [] {
        const char * e = getenv("FLE_PROMPT_CUTS");
        return e == nullptr ? 1 : std::max(0, atoi(e));
    }();
    return n;
}

inline int64_t schnitt_min(int stufe) {
    return stufe >= 2 ? praefix_min() : 512;
}

constexpr int schnitt_rest = 64;

// FLE_PROMPT_BATCH_VORAUS (default 3): what is built on a thread while the device reads a batch of a prompt; bit 0 the next batch of the prompt, bit 1 the draft context's
// batch of the current rows. 0 = off
inline int batch_voraus() {
    static const int n = [] {
        const char * e = getenv("FLE_PROMPT_BATCH_VORAUS");
        return e == nullptr ? 3 : std::max(0, atoi(e));
    }();
    return n;
}

// FLE_SPEC_PROMPT_KOPIE=1: copy the token list for every draft as before
inline bool spec_prompt_kopie() {
    static const bool an = [] {
        const char * e = getenv("FLE_SPEC_PROMPT_KOPIE");
        return e != nullptr && strcmp(e, "0") != 0;
    }();
    return an;
}

// how many tokens the next batch of a prompt will hold when it starts at `start`: the cuts of pre_decode() (server-context.cpp) again, for one slot with a plain text prompt.
// Only a guess that saves time when it is right: the server compares the batch it builds, and a wrong guess (or 0 = unknown) means rendering as always
inline int32_t naechster_schnitt(const common_chat_msg_spans & spans, int32_t start, int32_t n_total, int32_t n_batch, int32_t n_ubatch, int64_t pg, bool ckpt) {
    // the first place that cuts, from the places themselves: asking every token whether a message starts there took 1 to 17 ms per prompt (35,000 to 100,000 tokens, 72 to 400 messages)
    int32_t ende = std::max(start + 1, std::min(n_total, start + n_batch));
    if (!ckpt) {
        return ende - start;
    }
    const int cuts = schnitte();
    const auto nimm = [&](int64_t pos, bool gilt) {
        if (gilt && pos > start && pos < ende) {
            ende = (int32_t) pos;
        }
    };
    const int32_t last_user = spans.last_user_message_pos();
    int32_t       first_user = -1;
    for (const auto & s : spans.spans) {
        if (s.role == COMMON_CHAT_ROLE_USER && (first_user < 0 || (int32_t) s.pos < first_user)) {
            first_user = (int32_t) s.pos;
        }
    }
    const int64_t vor_ub = (int64_t) n_total - std::min(n_batch, 4 + n_ubatch), vor_4 = (int64_t) n_total - std::min(n_batch, 4);
    if (cuts == 0) {   // cut at a user message or not: unknown (pre_decode() looks at the checkpoints it has)
        nimm(vor_ub, true);
        nimm(vor_4, true);
        for (const auto & s : spans.spans) {
            if (s.role == COMMON_CHAT_ROLE_USER && (int32_t) s.pos > start && (int32_t) s.pos <= ende) {
                return 0;
            }
        }
        return pg > start && pg <= ende ? 0 : ende - start;
    }
    nimm(pg, true);
    nimm(last_user, last_user >= schnitt_min(cuts));
    nimm(first_user, first_user >= schnitt_min(cuts));
    nimm(vor_ub, vor_ub > last_user);
    nimm(vor_4, vor_4 != vor_ub && (start == 0 || vor_4 - start > schnitt_rest));
    return ende - start;
}

// FLE_PROMPT_SCHNITTFREI (default 1): no cuts for checkpoints in a prompt that Basalt reads. The same checkpoints exist, at the same token counts, but their states are saved while
// the device reads on. Needs FLE_PROMPT_CUTS > 0, a single text prompt in the batch and at least 256 rows; otherwise, and when Basalt is not ready, the prompt is cut as before.
//  1 = the last 4 tokens stay a batch of their own, as before in a decode window; it carries on from the state on the device (no write-back, no hand-over)
//  2 = the last 4 tokens are read with the rest, the logits of the first token come from the prompt chain: its kernels are coarser than the window's (4-bit inputs of the experts)
//  0 = off
inline int schnittfrei() {
    static const int n = [] {
        const char * e = getenv("FLE_PROMPT_SCHNITTFREI");
        return e == nullptr ? 1 : std::max(0, atoi(e));
    }();
    return n;
}

constexpr int32_t schnittfrei_min = 256; // rows: fewer are read as before
constexpr int     marken_max      = 4;   // states of one batch (page-locked memory for each)

// a checkpoint pre_decode() makes at one of its cuts
struct schnitt {
    int32_t pos; // tokens before it
    bool    pin; // FLE_CKPT_PRAEFIX
};

// the checkpoints pre_decode() would make while it reads the prompt from `start` on, cutting it as naechster_schnitt() says: the conditions of its do_checkpoint, one batch after the
// other. The first entry may be `start` itself (the state is there already). letzter: tokens of the last checkpoint there is, -1 = none
inline std::vector<schnitt> schnittplan(const common_chat_msg_spans & spans, int32_t start, int32_t n_total, int32_t n_batch, int32_t n_ubatch, int64_t pg, int64_t letzter,
        int32_t min_step) {
    std::vector<schnitt> plan;
    const int32_t last_user = spans.last_user_message_pos();
    for (int32_t c = start; c < n_total; ) {
        const int32_t n = naechster_schnitt(spans, c, n_total, n_batch, n_ubatch, pg, true);
        if (n <= 0) {
            break;
        }
        const bool pin = (int64_t) c == pg;
        if (c > 0 && (letzter < 0 || c == last_user || n_total < c + n + n_ubatch || pin || spans.is_user_start(c) || (int64_t) c > letzter + min_step)) {
            plan.push_back({ c, pin });
            letzter = c;
        }
        c += n;
    }
    return plan;
}

// where the batch from `start` on ends when the states of the plan are saved inside it; 0 = cut as before
inline int32_t schnittfrei_ende(const std::vector<schnitt> & plan, int32_t start, int32_t n_total, int32_t n_batch) {
    int32_t ende = std::min(n_total, start + n_batch);
    if (schnittfrei() == 1 && !plan.empty() && plan.back().pos == n_total - 4) {
        ende = std::min(ende, n_total - 4);
    }
    if (n_total - ende > 0 && n_total - ende < 4) { // no batch of 1 to 3 rows at the end: a single row would go through FLE's own graph
        ende = n_total - 4;
    }
    int     n = 0;
    int32_t p = 0;
    for (const auto & s : plan) {
        if (s.pos <= start || s.pos > ende) {
            continue;
        }
        if (++n > marken_max) { // no memory for this one: the batch ends at the one before it
            ende = p;
            break;
        }
        p = s.pos;
    }
    return ende - start >= schnittfrei_min ? ende : 0;
}

// FLE_CKPT_PIN (default 1): checkpoint copies over a page-locked buffer.
//
// A checkpoint of Qwen4-35B-A3B holds about 63 MiB of recurrent state. Without the switch the driver copies it into a new vector whose pages
// do not exist yet, and the device waits. Here one page-locked buffer is kept: the state comes over the bus at full speed, and a thread writes
// it into the checkpoint's vector while the next batch is decoded. The bytes are the same.
// The contents of a checkpoint may be read only after warten(); its size, positions and lifetime need no wait (the thread holds a reference).
inline bool pin_an() {
    static const bool an = [] {
        const char * e = getenv("FLE_CKPT_PIN");
        return e == nullptr || strcmp(e, "0") != 0;
    }();
    return an;
}

class kopie {
public:
    kopie() = default;
    kopie(const kopie &) = delete;
    kopie & operator=(const kopie &) = delete;
    ~kopie() { warten(); }

    void warten() {
        if (th.joinable()) {
            th.join();
        }
    }

    void freigeben() {
        warten();
        buf.reset();
        groesse = 0;
        fehlt   = false;
    }

    // as common_prompt_checkpoint::update_tgt(); false: nothing done (switched off, small state, no page-locked memory)
    bool update_tgt(const std::shared_ptr<common_prompt_checkpoint> & ckpt, llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
        if (!pin_an() || ctx == nullptr) {
            return false;
        }

        const size_t n = llama_state_seq_get_size_ext(ctx, seq_id, flags);
        if (n < 1024*1024) {
            return false;
        }

        warten(); // the buffer holds the last checkpoint until the thread is done
        if (!anlegen(n)) {
            return false;
        }

        uint8_t * src = (uint8_t *) ggml_backend_buffer_get_base(buf.get());

        const bool   neben = llama_fle_state_seq_get_async(ctx, src, n, seq_id, flags) == n; // FLE_CKPT_ASYNC
        const size_t n_got = neben ? n : llama_state_seq_get_data_ext(ctx, src, n, seq_id, flags);
        if (n_got != n) {
            GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", n, n_got);
        }

        ckpt->data_tgt.resize(n); // not initialized, see common_no_init_allocator

        auto schreiben = [ckpt, src, n, neben] {
            if (neben) {
                llama_fle_state_wait();
            }
            std::memcpy(ckpt->data_tgt.data(), src, n);
        };
        try {
            th = std::thread(schreiben);
        } catch (const std::system_error &) {
            schreiben();
        }
        return true;
    }

private:
    bool anlegen(size_t n) {
        if (n <= groesse) {
            return true;
        }
        if (fehlt) {
            return false;
        }

        buf.reset();
        groesse = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            if (buft == nullptr) {
                continue;
            }
            buf.reset(ggml_backend_buft_alloc_buffer(buft, n));
            // the backend may fall back to ordinary memory
            if (buf && ggml_backend_buffer_get_type(buf.get()) == buft) {
                groesse = n;
                return true;
            }
            buf.reset();
        }

        fehlt = true;
        return false;
    }

    ggml_backend_buffer_ptr buf;
    size_t                  groesse = 0;
    bool                    fehlt   = false;
    std::thread             th;
};

// FLE_PROMPT_SCHNITTFREI: the page-locked memory the states of a batch are saved to, and the threads that copy them from there into the checkpoints
class marken {
public:
    marken() = default;
    marken(const marken &) = delete;
    marken & operator=(const marken &) = delete;
    ~marken() { warten(); }

    // memory for up to n states of `bytes` bytes each, returns how many there are
    int holen(size_t bytes, int n) {
        if (bytes != groesse) {
            freigeben();
            groesse = bytes;
        }
        while ((int) puffer.size() < std::min(n, marken_max) && !fehlt) {
            ggml_backend_buffer_ptr b = pin_puffer(bytes);
            if (!b) {
                fehlt = true;
                break;
            }
            std::memset(ggml_backend_buffer_get_base(b.get()), 0, bytes); // the columns of pending rows are never written: zeros
            puffer.emplace_back();
            puffer.back().buf = std::move(b);
        }
        return (int) puffer.size();
    }

    // the states of the next decode, in ascending order; at most as many as holen() returned
    void anmelden(llama_context * ctx_, llama_seq_id seq_id, const std::vector<schnitt> & s) {
        ctx = ctx_;
        liste = s;
        fertig.assign(s.size(), false);
        platz.clear();
        std::vector<llama_pos> pos;
        std::vector<uint8_t *> dst;
        for (const auto & x : s) {
            platz.push_back(naechster); // the memory in turn: what was used longest ago is free first
            naechster = (naechster + 1) % puffer.size();
            pos.push_back(x.pos);
            dst.push_back((uint8_t *) ggml_backend_buffer_get_base(puffer[platz.back()].buf.get()));
        }
        llama_fle_marken(ctx, seq_id, (int32_t) pos.size(), pos.data(), dst.data(), groesse, [](void * user, int32_t i) {
            auto & m = *(marken *) user;
            m.puffer[m.platz[i]].warten();
        }, this);
    }

    void abmelden() {
        if (!liste.empty()) {
            llama_fle_marken(ctx, 0, 0, nullptr, nullptr, 0, nullptr, nullptr);
        }
        liste.clear();
    }

    // state i into the checkpoint, on a thread
    void uebernehmen(const std::shared_ptr<common_prompt_checkpoint> & ckpt, int i) {
        auto & p = puffer[platz[i]];
        const size_t n = groesse;
        ckpt->data_tgt.resize(n); // not initialized, see common_no_init_allocator
        auto schreiben = [ckpt, src = (const uint8_t *) ggml_backend_buffer_get_base(p.buf.get()), n] { std::memcpy(ckpt->data_tgt.data(), src, n); };
        p.warten();
        try {
            p.th = std::thread(schreiben);
        } catch (const std::system_error &) {
            schreiben();
        }
    }

    void warten() {
        for (auto & p : puffer) {
            p.warten();
        }
    }

    void freigeben() {
        warten();
        abmelden();
        puffer.clear();
        naechster = 0;
        groesse   = 0;
        fehlt     = false;
    }

    std::vector<schnitt> liste;  // of the current batch
    std::vector<bool>    fertig; // the checkpoint exists

private:
    struct platz_t {
        ggml_backend_buffer_ptr buf;
        std::thread             th;
        void warten() {
            if (th.joinable()) {
                th.join();
            }
        }
    };

    static ggml_backend_buffer_ptr pin_puffer(size_t n) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
            if (buft == nullptr) {
                continue;
            }
            ggml_backend_buffer_ptr b(ggml_backend_buft_alloc_buffer(buft, n));
            if (b && ggml_backend_buffer_get_type(b.get()) == buft) { // the backend may fall back to ordinary memory
                return b;
            }
        }
        return nullptr;
    }

    std::vector<platz_t> puffer;
    std::vector<size_t>  platz; // entry of liste -> memory
    size_t               naechster = 0;
    size_t               groesse   = 0;
    bool                 fehlt     = false;
    llama_context *      ctx       = nullptr;
};

} // namespace fle_ckpt
