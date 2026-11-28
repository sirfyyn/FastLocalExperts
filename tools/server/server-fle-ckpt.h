#pragma once

// FLE: pinned context checkpoint at the prefix boundary (switch FLE_CKPT_PRAEFIX=1, default OFF).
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

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace fle_ckpt {

inline bool praefix_an() {
    static const bool an = [] {
        const char * e = getenv("FLE_CKPT_PRAEFIX");
        return e != nullptr && atoi(e) != 0;
    }();
    return an;
}

// shorter prefixes are not worth a checkpoint (e.g. only BOS before the first message)
inline int64_t praefix_min() {
    static const int64_t n = [] {
        const char * e = getenv("FLE_CKPT_PRAEFIX_MIN");
        return (int64_t) (e ? std::max(1, atoi(e)) : 256);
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

// --- FLE_CACHE_LOAD_PIN=1 (default OFF): load from the RAM prompt cache despite a small f_keep ---
//
// server_prompt_cache::load skips stored prompts with f_keep = LCP/length < 0.25 ("don't trash large prompts").
// A stored 112k prompt that shares only 18k tokens with the new one (f_keep ~ 0.16) therefore never came back, and
// with hybrid models the slot recomputed everything ("forcing full prompt re-processing").
// load() restores the WHOLE stored state including its checkpoint list; the recurrence cannot be rolled back to the
// LCP position afterwards, but it can be rolled back to a checkpoint. So a prompt is only loaded if it has a pinned
// prefix checkpoint (fle_pinned) with n_tokens <= LCP that is at least FLE_CACHE_LOAD_MIN_TOKENS (default 4096) large.
// Switched off: laden_an() is a static bool check.

inline bool laden_an() {
    static const bool an = [] {
        const char * e = getenv("FLE_CACHE_LOAD_PIN");
        return e != nullptr && atoi(e) != 0;
    }();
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

} // namespace fle_ckpt
