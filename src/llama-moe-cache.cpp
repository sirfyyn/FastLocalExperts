#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    // FLE_MOE_HYBRID_ROWS (Marble V5c): a miss used by more tokens of the ubatch is uploaded instead of computed on the CPU, 0 no limit
    int32_t cpu_max_rows = 0;

    // FLE_MOE_ADMIT_CRF=<x> (Marble cache policy, default 0 = off): admission by frequency
    // a miss whose CRF after this use is below x is uploaded as before, but its slot is a pass-through slot: victim() takes
    // pass-through slots first (oldest first), so a rare expert evicts the previous rare expert instead of a hot one
    // a hit on a pass-through slot admits it (second use while still on the device); the CRF of every expert is retained across
    // evictions, so an expert used again within ~half_life*log2(1/(x-1)) tokens is admitted at its next miss
    // x = 1.5: admitted if used before within 128 tokens; x >= 1e9: nothing is admitted (the cache keeps its profile, like
    // --moe-expert-cache-inserts 0 of FLE 1.2.x). Only where an expert is held changes, never the computation.
    float admit_crf = 0.0f;
    std::vector<uint8_t> pass_of;  // [n_slots] 1 if the slot holds a pass-through expert
    std::vector<int32_t> pass_q;   // pass-through slots in the order they were filled, stale entries are skipped
    size_t pass_head = 0;
    size_t n_admit   = 0;          // misses admitted to the cache
    size_t n_pass    = 0;          // misses held in a pass-through slot
    size_t n_promote = 0;          // pass-through slots admitted by a hit

    void set_pass(int32_t s, bool on) {
        if (pass_of.empty()) {
            return;
        }
        pass_of[s] = on ? 1 : 0;
        if (on) {
            pass_q.push_back(s);
        }
    }

    // the oldest pass-through slot that this plan() does not select, -1 if none
    int32_t pass_victim(int32_t il) {
        while (pass_head < pass_q.size() && !pass_of[pass_q[pass_head]]) {
            pass_head++;
        }
        if (pass_head > 4096 && pass_head*2 > pass_q.size()) {
            pass_q.erase(pass_q.begin(), pass_q.begin() + pass_head);
            pass_head = 0;
        }
        for (size_t i = pass_head; i < pass_q.size(); ++i) {
            const int32_t s = pass_q[i];
            if (pass_of[s] && !is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        pass_of.assign(admit_crf > 0.0f ? n_slots : 0, 0);
        pass_q.clear();
        pass_head = 0;
    }

    // FLE_UBATCH_LEND: the group comes back with n_new slots (fewer); it keeps its experts with the highest CRF (then the most
    // recently used) in slots 0.., the CRF, last use and clocks of all experts stay; the slot maps of the layers of the group
    // (layers) are rewritten, pass-through marks are dropped
    void shrink(int32_t n_new, const std::vector<int32_t> & layers) {
        std::vector<int32_t> keys;
        for (int32_t s = 0; s < n_slots; ++s) {
            if (key_of[s] >= 0) {
                keys.push_back(key_of[s]);
            }
        }
        std::sort(keys.begin(), keys.end(), [&](int32_t a, int32_t b) {
            return crf[a] != crf[b] ? crf[a] > crf[b] : (last_use[a] != last_use[b] ? last_use[a] > last_use[b] : a < b);
        });
        if ((int32_t) keys.size() > n_new) {
            keys.resize(n_new);
        }
        std::vector<float>     crf_keep      = std::move(crf);
        std::vector<int64_t>   last_use_keep = std::move(last_use);
        std::vector<int64_t>   clock_keep    = std::move(clock);
        std::vector<int32_t *> maps          = std::move(slot_map);
        const size_t admit_keep = n_admit, pass_keep = n_pass, promote_keep = n_promote;
        init((int32_t) maps.size(), n_expert, n_new);
        crf      = std::move(crf_keep);
        last_use = std::move(last_use_keep);
        clock    = std::move(clock_keep);
        slot_map = std::move(maps);
        n_admit = admit_keep; n_pass = pass_keep; n_promote = promote_keep;
        n_filled = 0;
        for (int32_t il : layers) {
            std::fill(slot_map[il], slot_map[il] + n_expert, empty);
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            const int32_t s = (int32_t) i;
            key_of[s] = keys[i];
            slot_map[key_layer(keys[i])][key_expert(keys[i])] = s;
            move(s, class_of(keys[i]));
            n_filled++;
        }
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) {
        int32_t res = -1;
        double res_score = -1.0;
        if (!pass_of.empty()) {
            // an empty slot first, as below (the head of class 0 holds the empty slots until the cache is full)
            const int32_t s0 = candidate(0, il);
            if (s0 >= 0 && key_of[s0] < 0) {
                return s0;
            }
            const int32_t sp = pass_victim(il);
            if (sp >= 0) {
                return sp;
            }
        }
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
                if (!pass_of.empty() && pass_of[slots[e]]) {
                    pass_of[slots[e]] = 0; // used again while on the device: admitted
                    n_promote++;
                }
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (!pass_of.empty() && n_zero > 0 && n_filled == n_slots) {
            // FLE_MOE_ADMIT_CRF with misses on the CPU (--moe-cache-cpu-share > 0, full cache): the admission decides instead of the
            // fixed share, every miss below the CRF goes to the CPU and is neither uploaded nor cached (FLE 1.2.x: inserts by
            // frequency, inserts 0 for x >= 1e9); a miss without a free zero slot is uploaded as below
            n_c = (size_t) std::count_if(misses.begin(), misses.end(), [&](int32_t e) { return crf[make_key(il, e)] < admit_crf; });
        }
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                int64_t  rows = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                            rows++;
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero || (cpu_max_rows > 0 && rows > cpu_max_rows)) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            if (!pass_of.empty()) {
                const bool pass = crf[key] < admit_crf;
                set_pass(s, pass);
                (pass ? n_pass : n_admit)++;
            }
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }

    // FLE_MOE_CACHE_PREFETCH (Marble V5b): slots for the experts predicted for layer il_next, right after plan() of layer il
    // the experts selected by that plan() keep their slots (is_selected), and so do the predicted experts of il_next
    // (pf_seen[e] == pf_gen); a predicted expert enters at the MRU end of class 0 without use(), so a wrong prediction
    // is the first to be evicted, and a right one is used by the plan() of il_next as a hit
    // returns the fills, at most max_fills, in the order of the predictions
    std::vector<uint32_t> pf_seen;
    uint32_t pf_gen = 0;

    void prefetch(int32_t il, int32_t il_next, const std::vector<int32_t> & pred, int32_t max_fills, std::vector<fill> & fills) {
        fills.clear();
        if (pf_seen.size() != (size_t) n_expert) {
            pf_seen.assign(n_expert, 0);
        }
        if (++pf_gen == 0) {
            std::fill(pf_seen.begin(), pf_seen.end(), 0);
            pf_gen = 1;
        }
        for (int32_t e : pred) {
            pf_seen[e] = pf_gen;
        }
        auto keep = [&](int32_t key) {
            return key >= 0 && (is_selected(il, key) || (key_layer(key) == il_next && pf_seen[key_expert(key)] == pf_gen));
        };
        int32_t * slots = slot_map[il_next];
        for (int32_t e : pred) {
            if ((int32_t) fills.size() >= max_fills) {
                break;
            }
            if (slots[e] < n_slots) {
                continue; // cached (or filled by this prefetch already)
            }
            // victim() among the slots that are not kept
            int32_t s = -1;
            double s_score = -1.0;
            for (int c = 0; c < n_class; ++c) {
                int32_t t = head[c];
                while (t >= 0 && keep(key_of[t])) {
                    t = next[t];
                }
                if (t < 0) {
                    continue;
                }
                const int32_t key = key_of[t];
                if (key < 0) {
                    s = t; // unused slot
                    break;
                }
                const double score = std::ldexp((double) (clock[key_layer(key)] - last_use[key]), -c); // age/2^class
                if (score > s_score) {
                    s       = t;
                    s_score = score;
                }
            }
            if (s < 0) {
                break;
            }
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            key_of[s] = make_key(il_next, e);
            slots[e]  = s;
            move(s, 0);
            if (!pass_of.empty()) {
                pass_of[s] = 0; // a prefetched expert competes like before (first evicted by its age if not used)
            }
            fills.push_back({ e, s });
        }
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;

        // FLE_UBATCH_LEND: a lend group has its own banks and buffer, which a large ubatch borrows
        bool lendable = false;
        bool lent     = false;
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // FLE_BASALT_MOE_CACHE (Marble MoE): bumped by every copy() (FLE's own graph planned a cached layer), so that Basalt's
    // decode mirrors the slot maps again; Basalt's own fills come back through basalt_assign and do not bump it
    uint64_t gen = 1;
    size_t   basalt_fills = 0;

    // FLE_MOE_CACHE_PROFILE=<file> (Marble V5): a learned usage profile of the experts in decode, as Basalt's expert cache
    // starts from one. If the file matches the model, the cache starts filled with the most used experts of each group
    // (their CRF seeded from the counts) instead of empty. With FLE_MOE_CACHE_PROFILE_SAVE=1 the counts of this run's
    // small ubatches (decode, draft verification; prefill does not count) are added and the file is written on exit.
    // Which experts are cached never changes a result while no miss is computed on the CPU (--moe-cache-cpu-share 0).
    std::string prof_path;
    bool        prof_save = false;
    int32_t     prof_n_expert = 0;
    uint64_t    prof_key = 0;             // sum of the host expert bytes of all groups, to reject the profile of another model
    std::vector<uint64_t> prof_counts;    // [n_layer*n_expert] uses by small ubatches, the loaded profile plus this run

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    // FLE_MOE_CACHE_PREFETCH=K (Marble V5b, off by default): in decode and draft verification (ubatch <= 8), the router of layer
    // il+1 is applied to the expert input of layer il (K experts per token), and the copy callback of layer il uploads the
    // predicted experts that are not cached on a side stream, so the upload runs while layer il computes. The main stream
    // waits (an event, no host sync) only for the uploads a later layer reads or overwrites, so a wrong prediction does not
    // hold it up. Lossless: a prediction only decides what is cached; a wrong one costs bus time and the slot of the least
    // valuable expert. Needs pinned host experts (FLE_MOE_PINNED=1), since an upload from pageable memory would block the
    // host. FLE_MOE_CACHE_PREFETCH_MAX: uploads per layer (default 2: about one layer of time at 7 GB/s, Gen4 x4).
    int32_t pf_k   = 0;
    int32_t pf_max = 2;
    std::vector<ggml_tensor *> pf_gate_next; // [n_layer] router weight of layer il+1 if it is cached in the group of il
    struct pf_graph_entry {
        const ggml_tensor * sel  = nullptr; // the ids of the lookup this prediction belongs to (one graph build)
        ggml_tensor       * pred = nullptr; // [n_expert, n_tokens] I32, the experts of il+1 ranked by its router
    };
    mutable std::vector<pf_graph_entry> pf_graph; // [n_layer], set by build_lookup
    // per device: the side stream, an event after each upload (two rounds of pf_max, alternating), the uploads of the
    // latest round still in flight, and the event that ends all older uploads; the side stream is FIFO, so waiting for
    // an event waits for every upload recorded before it
    struct pf_flight {
        int32_t il;
        int32_t expert;
        int32_t slot;
        ggml_backend_event_t ev; // recorded after this upload
    };
    struct pf_device {
        ggml_backend_t side = nullptr;
        std::vector<ggml_backend_event_t> ev; // [2*pf_max]
        int half = 0;
        std::vector<pf_flight> latest;          // the uploads of the latest round, in upload order
        ggml_backend_event_t older = nullptr;   // ends the uploads before the latest round, nullptr if waited for
        ggml_backend_event_t last  = nullptr;   // ends all uploads, nullptr if waited for
    };
    std::vector<pf_device> pf_dev; // [n_device]
    std::vector<int32_t> pf_ids;
    std::vector<int32_t> pf_pred;
    std::vector<moe_cache_lru::fill> pf_fills;
    struct pf_counts {
        size_t rounds    = 0; // copy callbacks with a prediction
        size_t predicted = 0; // distinct predicted experts
        size_t cached    = 0; // of these already cached
        size_t uploaded  = 0; // uploaded on the side stream
        size_t used      = 0; // of these selected by the next layer
        size_t waits     = 0; // copy callbacks whose main stream waited for an upload of the side stream
        size_t bytes     = 0;
    } pf_stats;

    // FLE_MOE_HYBRID=1 (Marble V5c, off by default; the hybrid path of the own MoE line, as FLE_MC_OVERLAP in 1.2.x):
    // in decode and draft verification the CPU computes the misses of a cached layer from the host experts while the device
    // computes the hits, instead of the device waiting for their upload over PCIe. The graph and scheduler parts are the
    // ones of --moe-cache-cpu-share: the hits read the cache, a miss reads a zero slot on the device and is computed by the
    // CPU part of the layer, the two [n_embd, n_expert_used, n_tokens] results are added (each reads the other as zero), so
    // the experts are combined in the same order as before; ggml_backend_sched_prefetch_inputs copies the inputs of the CPU
    // part before the device split starts, so the CPU part runs while the device computes the hits. The switch sets the
    // share to 1 (all misses on the CPU once the cache is full) unless --moe-cache-cpu-share gives one: with a share below 1
    // the misses with the highest CRF are uploaded and cached (admission of the frequent ones), the rest go to the CPU.
    // FLE_MOE_HYBRID_ROWS=R: a miss used by more than R tokens of the ubatch is uploaded instead (Basalt sends experts with
    // many rows over the bus), default 0 = no limit. Large batches (prefill, > 31 tokens) do not change: the device offloads them.
    // Lossy: the CPU kernels quantize the activation to Q8_K (the CUDA MMVQ kernels to Q8_1) and the CUDA SwiGLU uses fast
    // math, so a miss computed on the CPU is not bit-equal to a hit; gate KLD <= +0.0017 per text before use.
    // Not with FLE_BASALT_MOE_CACHE (Basalt's decode stages its misses on the device; the Basalt side of V5c is not built):
    // with both set, the hybrid stays off.
    // FLE_MOE_HYBRID_REDUCE=1 (with FLE_MOE_HYBRID): the CPU part weights and sums its misses itself and the device adds that sum to the
    // sum of the hits (40 KB instead of 320 KB per layer over the bus at 4 tokens); the order of the sum changes where a token has misses
    // on the CPU, the run is lossy anyway. Off: the expert outputs are added before the one weighted sum, in the order as before.
    bool    hybrid        = false;
    bool    hybrid_reduce = false;
    int32_t hybrid_rows   = 0;

    void hybrid_init() {
        const char * e = getenv("FLE_MOE_HYBRID");
        if (e == nullptr || atoi(e) == 0) {
            return;
        }
        if (const char * b = getenv("FLE_BASALT_MOE_CACHE"); b != nullptr && atoi(b) != 0) {
            LLAMA_LOG_WARN("[fle-moe-hybrid] OFF: FLE_BASALT_MOE_CACHE is set, Basalt's decode stages the misses on the device "
                "(the Basalt side of the hybrid path is not built)\n");
            return;
        }
        hybrid = true;
        if (cpu_share <= 0.0f) {
            cpu_share = 1.0f;
        }
        if (const char * r = getenv("FLE_MOE_HYBRID_ROWS"); r != nullptr) {
            hybrid_rows = std::max(0, atoi(r));
        }
        if (const char * r = getenv("FLE_MOE_HYBRID_REDUCE"); r != nullptr) {
            hybrid_reduce = atoi(r) != 0;
        }
        LLAMA_LOG_INFO("[fle-moe-hybrid] ON: misses of small ubatches (not offloaded by the device) computed on the CPU once the cache "
            "is full, share %.2f, rows limit %d (0 = none), sum on the CPU %s; lossy, KLD gate +0.0017\n", (double) cpu_share, hybrid_rows,
            hybrid_reduce ? "on" : "off");
    }

    // FLE_UBATCH_LEND (see llama_moe_cache::lend): bytes each device keeps in lend groups, 0 if off
    size_t lend_bytes = 0;
    struct lend_counts {
        size_t n       = 0; // lends
        size_t groups  = 0; // groups lent
        size_t bytes   = 0; // bytes lent
        size_t shrunk  = 0; // groups that came back with fewer slots
        size_t failed  = 0; // returns that failed (the group stays lent)
        size_t slots   = 0; // slots refilled
        double ms      = 0.0;
    } lend_stats;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
            size_t lend_bytes_in) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += ggml_nbytes(t);
                devices[id].host_bytes += ggml_nbytes(t);
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        hybrid_init();

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            return group_alloc_size(g, n_slots);
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // FLE_MOE_CACHE_AUTO=<reserve MiB> (Marble cache policy, budget fit of the MoE line, default off): the cache takes
        // the free device memory at this point (weights and KV cache are allocated) minus the reserve, instead of --moe-cache-mib
        // the reserve must cover what is allocated later: compute buffers, the draft/MTP context, CUDA graphs and Basalt's arena
        // (Tess iq4xs 40k, ub 512, MTP n3 on 16 GB: about 2,200 MiB; with FLE_BASALT_MOE_CACHE about 500 MiB more)
        // with no_alloc (the memory estimate of -fit) --moe-cache-mib stays the estimate; the cache never exceeds all host experts
        if (const char * a = getenv("FLE_MOE_CACHE_AUTO"); a != nullptr && *a != '\0' && !no_alloc) {
            const size_t reserve = (size_t) std::max(0LL, atoll(a)) << 20;
            size_t avail = 0;
            size_t free_sum = 0;
            for (device & d : devices) {
                if (d.host_bytes == 0) {
                    continue;
                }
                size_t free;
                size_t total;
                ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &free, &total);
                free_sum += free;
                avail    += free > reserve ? free - reserve : 0;
            }
            if (avail > 0) {
                LLAMA_LOG_INFO("[fle-moe-budget] FLE_MOE_CACHE_AUTO: %.0f MiB free, reserve %.0f MiB: cache %.0f MiB instead of %.0f MiB (--moe-cache-mib)\n",
                    free_sum/1048576.0, reserve/1048576.0, avail/1048576.0, size/1048576.0);
                size = avail;
            } else {
                LLAMA_LOG_WARN("[fle-moe-budget] FLE_MOE_CACHE_AUTO: %.0f MiB free is not more than the reserve %.0f MiB: --moe-cache-mib %.0f MiB stays\n",
                    free_sum/1048576.0, reserve/1048576.0, size/1048576.0);
            }
        }
        float admit_crf = 0.0f;
        if (const char * a = getenv("FLE_MOE_ADMIT_CRF"); a != nullptr && *a != '\0') {
            admit_crf = std::max(0.0f, (float) atof(a));
            LLAMA_LOG_INFO("[fle-moe-admit] FLE_MOE_ADMIT_CRF=%g: misses below this CRF go to pass-through slots%s\n", admit_crf,
                admit_crf >= 1e9f ? " (nothing is admitted, the cache keeps its start)" : "");
        }

        // FLE_UBATCH_LEND: the trailing layers of each group form a lend group, sized so that the lend groups of a device hold
        // at least lend_bytes of its budget (each group gives its share by host bytes); a lend group has its own LRU and buffer
        lend_bytes = lend_bytes_in;
        if (lend_bytes > 0 && n_zero > 0) {
            LLAMA_LOG_WARN("[fle-lend] FLE_UBATCH_LEND needs --moe-cache-cpu-share 0 (a lent layer would compute small ubatches on the CPU): off\n");
            lend_bytes = 0;
        }
        if (lend_bytes > 0) {
            if (const char * b = getenv("FLE_BASALT_MOE_CACHE"); b != nullptr && strcmp(b, "1") == 0) {
                LLAMA_LOG_WARN("[fle-lend] FLE_UBATCH_LEND with FLE_BASALT_MOE_CACHE=1: Basalt keeps the bank addresses, lend off\n");
                lend_bytes = 0;
            }
        }
        if (lend_bytes > 0) {
            std::vector<group> lend_groups;
            for (group & g : groups) {
                const device & d = devices[g.id];
                const size_t n_l = g.layers.size();
                if (n_l < 2 || d.host_bytes == 0 || split_sum <= 0.0) {
                    continue;
                }
                const double budget = (double) size*d.split/split_sum*g.host_bytes/d.host_bytes;
                const double want   = (double) lend_bytes*g.host_bytes/d.host_bytes;
                size_t m = budget > 0.0 ? (size_t) std::ceil(want/budget*n_l) : n_l;
                m = std::clamp<size_t>(m, 1, n_l - 1);
                group lg;
                lg.id       = g.id;
                lg.ref      = g.ref;
                lg.lendable = true;
                lg.layers.assign(g.layers.end() - m, g.layers.end());
                lg.host_bytes = g.host_bytes/n_l*m; // a group has one layout: every layer has the same expert bytes
                g.layers.resize(n_l - m);
                g.host_bytes -= lg.host_bytes;
                lend_groups.push_back(std::move(lg));
            }
            for (group & lg : lend_groups) {
                groups.push_back(std::move(lg));
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.admit_crf = admit_crf;
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            g.lru.cpu_max_rows = hybrid_rows;
            if (!g.lendable) {
                n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());
            }
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            if (g.lendable) {
                g.ctx = init_ctx(g.ref.size()*(1 + g.layers.size()));
            }
            ggml_context * ctx = g.lendable ? g.ctx.get() : devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            if (g.lendable) {
                g.buf_size = alloc_size(g, g.n_slots);
            } else {
                devices[g.id].buf_size += alloc_size(g, g.n_slots);
            }
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        for (group & g : groups) {
            if (!g.ctx) {
                continue;
            }
            g.buf = llama_memory_bufs::alloc_buf(g.ctx.get(), devices[g.id].buft, no_alloc, "MoE cache (lend group)");
            if (!no_alloc) {
                ggml_backend_buffer_clear(g.buf.get(), 0);
                g.buf_size = ggml_backend_buffer_get_size(g.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }

            profile_init(model);
            prefetch_init(model);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        for (group & g : groups) {
            if (g.buf) {
                ggml_backend_buffer_set_usage(g.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            size_t lend_total = 0;
            for (const group & g : groups) {
                if (g.id == (int32_t) id && g.lendable) {
                    lend_total += g.buf_size;
                }
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), (d.buf_size + lend_total)/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)%s\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used), g.lendable ? " [fle-lend] lend group" : "");
                }
            }
            if (lend_total > 0) {
                LLAMA_LOG_INFO("[fle-lend] %s: %.2f MiB of the cache in lend groups (asked %.2f MiB, FLE_UBATCH_LEND)\n",
                    ggml_backend_buft_name(d.buft), lend_total/1024.0/1024.0, lend_bytes/1024.0/1024.0);
            }
        }
    }

    size_t group_alloc_size(const group & g, int32_t n_slots) const {
        const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
        size_t res = 0;
        for (const ggml_tensor * t : g.ref) {
            res += GGML_PAD(t->nb[2]*(n_slots + n_zero + 1), alignment);
        }
        return res;
    }

    // FLE_UBATCH_LEND: no upload of the side stream may still write into a bank that goes away
    void prefetch_sync(int32_t id) {
        if ((size_t) id >= pf_dev.size()) {
            return;
        }
        pf_device & pd = pf_dev[id];
        if (pd.side != nullptr) {
            ggml_backend_synchronize(pd.side);
        }
        pd.latest.clear();
        pd.older = nullptr;
        pd.last  = nullptr;
    }

    size_t lend_size(ggml_backend_t backend) const {
        size_t res = 0;
        for (const group & g : groups) {
            if (g.lendable && !g.lent && g.buf && devices[g.id].backend == backend) {
                res += g.buf_size;
            }
        }
        return res;
    }

    size_t lend(ggml_backend_t backend, size_t bytes) {
        if (lend_bytes == 0 || bytes == 0) {
            return 0;
        }
        size_t freed = 0;
        for (size_t i = groups.size(); i-- > 0 && freed < bytes; ) {
            group & g = groups[i];
            if (!g.lendable || g.lent || !g.buf || devices[g.id].backend != backend) {
                continue;
            }
            prefetch_sync(g.id);
            ggml_backend_synchronize(devices[g.id].backend);
            freed += g.buf_size;
            g.buf.reset();
            for (ggml_tensor * t = ggml_get_first_tensor(g.ctx.get()); t != nullptr; t = ggml_get_next_tensor(g.ctx.get(), t)) {
                t->data   = nullptr;
                t->buffer = nullptr;
            }
            g.lent = true;
            lend_stats.groups++;
        }
        if (freed > 0) {
            lend_stats.n++;
            lend_stats.bytes += freed;
            gen++;
        }
        return freed;
    }

    // a lent group that does not fit any more (the device pools grew during the large ubatch) comes back with n_new slots:
    // it keeps its experts with the highest CRF, the CRF and the clocks of all experts stay
    void lend_shrink(group & g, int32_t n_new) {
        g.lru.shrink(n_new, g.layers);
        g.n_slots = n_new;
        // the tensors are not allocated: their shapes may change
        for (ggml_tensor * bank : g.banks) {
            bank->ne[2] = n_new + n_zero + 1;
            bank->nb[3] = bank->nb[2]*bank->ne[2];
        }
        for (int32_t il : g.layers) {
            for (const ggml_tensor * w : layers[il].experts) {
                ggml_tensor * cached = bindings.at(w).cached;
                cached->ne[2] = n_new + n_zero;
                cached->nb[3] = cached->nb[2]*cached->ne[2];
            }
        }
    }

    void lend_return() {
        if (lend_bytes == 0) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        bool any = false;
        for (group & g : groups) {
            if (!g.lent) {
                continue;
            }
            any = true;
            const device & d = devices[g.id];
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(g.ctx.get(), d.buft);
            if (b == nullptr) {
                // what the large ubatch left in the device pools stays there: the group comes back with the slots that fit
                for (ggml_tensor * t = ggml_get_first_tensor(g.ctx.get()); t != nullptr; t = ggml_get_next_tensor(g.ctx.get(), t)) {
                    t->data   = nullptr;
                    t->buffer = nullptr;
                }
                size_t free_mem  = 0;
                size_t total_mem = 0;
                ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &free_mem, &total_mem);
                const size_t margin = (size_t) 64 << 20;
                int32_t n_new = g.n_slots;
                while (n_new > 0 && group_alloc_size(g, n_new) + margin > free_mem) {
                    n_new--;
                }
                if (n_new >= n_expert_used) {
                    LLAMA_LOG_WARN("[fle-lend] a lend group of %zu layers comes back with %d of %d slots (%.0f MiB free)\n",
                        g.layers.size(), n_new, g.n_slots, free_mem/1048576.0);
                    lend_shrink(g, n_new);
                    lend_stats.shrunk++;
                    b = ggml_backend_alloc_ctx_tensors_from_buft(g.ctx.get(), d.buft);
                }
                if (b == nullptr) {
                    for (ggml_tensor * t = ggml_get_first_tensor(g.ctx.get()); t != nullptr; t = ggml_get_next_tensor(g.ctx.get(), t)) {
                        t->data   = nullptr;
                        t->buffer = nullptr;
                    }
                    LLAMA_LOG_ERROR("[fle-lend] a lend group of %zu layers cannot come back (%.0f MiB free): its layers stay uncached\n",
                        g.layers.size(), free_mem/1048576.0);
                    lend_stats.failed++;
                    continue;
                }
            }
            g.buf.reset(b);
            ggml_backend_buffer_set_usage(b, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_buffer_clear(b, 0);
            g.buf_size = ggml_backend_buffer_get_size(b);

            // refill: every slot gets its expert again, from the host experts on the stream of the device
            const moe_cache_lru & lru = g.lru;
            for (int32_t s = 0; s < lru.n_slots; ++s) {
                const int32_t key = lru.key_of[s];
                if (key < 0) {
                    continue;
                }
                const layer & l = layers[key/lru.n_expert];
                const int32_t e = key%lru.n_expert;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t sz = w->nb[2];
                    ggml_backend_tensor_set_async(d.backend, g.banks[ip], (const uint8_t *) w->data + (size_t) e*sz, (size_t) s*sz, sz);
                }
                lend_stats.slots++;
            }
            ggml_backend_synchronize(d.backend);
            g.lent = false;
        }
        if (any) {
            gen++;
            lend_stats.ms += (ggml_time_us() - t0)/1000.0;
        }
    }

    void prefetch_init(const llama_model & model) {
        pf_graph.assign(layers.size(), {});
        pf_gate_next.assign(layers.size(), nullptr);
        const char * v = getenv("FLE_MOE_CACHE_PREFETCH");
        const int k = v != nullptr ? atoi(v) : 0;
        if (k <= 0) {
            LLAMA_LOG_INFO("[fle-moe-cache-prefetch] off (FLE_MOE_CACHE_PREFETCH=%s)\n", v != nullptr ? v : "not set");
            return;
        }
        if (const char * m = getenv("FLE_MOE_CACHE_PREFETCH_MAX"); m != nullptr && atoi(m) > 0) {
            pf_max = atoi(m);
        }
        pf_k = std::min(k, n_expert_used);

        // the uploads must not block the host: all host experts of the cached layers in the pinned host buffer of their device
        for (const group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            ggml_backend_buffer_type_t pinned = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[g.id].backend));
            for (int32_t il : g.layers) {
                for (const ggml_tensor * t : layers[il].experts) {
                    if (pinned == nullptr || ggml_backend_buffer_get_type(t->buffer) != pinned) {
                        LLAMA_LOG_WARN("[fle-moe-cache-prefetch] %s is not in pinned host memory (FLE_MOE_PINNED=1 missing?): prefetch off\n", t->name);
                        pf_k = 0;
                        return;
                    }
                }
            }
        }

        pf_dev.assign(devices.size(), {});
        for (size_t id = 0; id < devices.size(); ++id) {
            if (devices[id].host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(devices[id].backend);
            pf_device & pd = pf_dev[id];
            pd.side = ggml_backend_dev_init(dev, nullptr);
            bool ok = pd.side != nullptr;
            for (int32_t i = 0; ok && i < 2*pf_max; ++i) {
                pd.ev.push_back(ggml_backend_event_new(dev));
                ok = pd.ev.back() != nullptr;
            }
            if (!ok) {
                LLAMA_LOG_WARN("[fle-moe-cache-prefetch] no side stream or events on %s: prefetch off\n", ggml_backend_dev_name(dev));
                prefetch_free();
                pf_k = 0;
                return;
            }
        }

        // the router of the next layer, if that layer is cached in the same group (same slots and LRU)
        // only routers whose ranking is the ranking of their logits: no selection bias, no expert groups
        // the nextn (MTP) layers run in their own graph from another input: the last main layer does not predict them
        int32_t n_pred_layers = 0;
        const size_t n_main = layers.size() - std::min<size_t>(model.hparams.n_layer_nextn, layers.size());
        for (size_t il = 0; il + 1 < n_main; ++il) {
            const layer & l  = layers[il];
            const layer & ln = layers[il + 1];
            if (l.ig < 0 || ln.ig != l.ig || groups[l.ig].n_slots == 0) {
                continue;
            }
            const llama_layer & mn = model.layers[il + 1];
            if (mn.ffn_gate_inp == nullptr || mn.ffn_exp_probs_b != nullptr || mn.ffn_gate_inp_b != nullptr || model.hparams.n_expert_groups > 1 ||
                mn.ffn_gate_inp->ne[1] != groups[l.ig].ref[0]->ne[2]) {
                continue;
            }
            pf_gate_next[il] = mn.ffn_gate_inp;
            n_pred_layers++;
        }
        LLAMA_LOG_INFO("[fle-moe-cache-prefetch] on: %d predicted experts per token, at most %d uploads per layer, %d layers predict the next one\n",
            pf_k, pf_max, n_pred_layers);
    }

    void prefetch_free() {
        for (pf_device & pd : pf_dev) {
            if (pd.side != nullptr) {
                ggml_backend_synchronize(pd.side);
            }
            for (ggml_backend_event_t ev : pd.ev) {
                if (ev != nullptr) {
                    ggml_backend_event_free(ev);
                }
            }
            pd.ev.clear();
            if (pd.side != nullptr) {
                ggml_backend_free(pd.side);
                pd.side = nullptr;
            }
            pd.latest.clear();
            pd.older = nullptr;
            pd.last  = nullptr;
        }
    }

    // the experts predicted for layer il_next (pf_ids, read by the copy callback of layer il together with its selected experts),
    // uploaded on the side stream of device id after the uploads of layer il were queued on the main stream
    void prefetch_upload(int32_t id, int32_t il, int32_t il_next, int64_t n_tokens, int64_t row) {
        group & g = groups[layers[il].ig];
        const layer & ln = layers[il_next];

        // distinct predictions, the first choice of every token before the second (pf_ids: [row, n_tokens], descending)
        pf_pred.clear();
        for (int32_t r = 0; r < pf_k; ++r) {
            for (int64_t t = 0; t < n_tokens; ++t) {
                const int32_t e = pf_ids[t*row + r];
                if (e < 0 || e >= g.lru.n_expert || std::find(pf_pred.begin(), pf_pred.end(), e) != pf_pred.end()) {
                    continue;
                }
                pf_pred.push_back(e);
            }
        }
        pf_stats.rounds++;
        pf_stats.predicted += pf_pred.size();
        {
            const int32_t * slots = g.lru.slot_map[il_next];
            for (int32_t e : pf_pred) {
                pf_stats.cached += slots[e] < g.n_slots;
            }
        }

        g.lru.prefetch(il, il_next, pf_pred, pf_max, pf_fills);
        if (pf_fills.empty()) {
            return;
        }

        // the callback of layer il waited for the round before (or left the rest of it in older): a new round, in the other half
        // of the events; an event of that half may be reused, the waits on it are already queued
        pf_device & pd = pf_dev[id];
        GGML_ASSERT(pd.latest.empty());
        pd.half = 1 - pd.half;
        for (size_t i = 0; i < pf_fills.size(); ++i) {
            const auto & f = pf_fills[i];
            for (size_t ip = 0; ip < ln.experts.size(); ++ip) {
                const ggml_tensor * w    = ln.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = w->nb[2];
                ggml_backend_tensor_set_async(pd.side, bank, (const uint8_t *) w->data + f.expert*expert_size, f.slot*expert_size, expert_size);
                pf_stats.bytes += expert_size;
            }
            ggml_backend_event_t ev = pd.ev[pd.half*pf_max + i];
            ggml_backend_event_record(ev, pd.side);
            pd.latest.push_back({ il_next, f.expert, f.slot, ev });
            pd.last = ev;
        }
        pf_stats.uploaded += pf_fills.size();
    }

    // the main stream of device id waits for all uploads of the side stream (a no-op without one in flight)
    void prefetch_wait_all(int32_t id) {
        if ((size_t) id >= pf_dev.size()) {
            return;
        }
        pf_device & pd = pf_dev[id];
        if (pd.last != nullptr) {
            ggml_backend_event_wait(devices[id].backend, pd.last);
        }
        pd.latest.clear();
        pd.older = nullptr;
        pd.last  = nullptr;
    }

    // in the copy callback of layer il, before plan(): the uploads of older rounds had at least a layer of time, wait for them all
    void prefetch_wait_older(int32_t id) {
        if ((size_t) id >= pf_dev.size()) {
            return;
        }
        pf_device & pd = pf_dev[id];
        if (pd.older != nullptr) {
            ggml_backend_event_wait(devices[id].backend, pd.older);
            pd.older = nullptr;
        }
    }

    // after plan() of layer il, before its uploads: wait for the uploads of the latest round up to the last one that this layer
    // reads (a predicted expert it selected) or overwrites (a slot its fills take); the rest stays in flight as older
    void prefetch_wait_needed(int32_t id, int32_t il, const moe_cache_lru & lru) {
        if ((size_t) id >= pf_dev.size()) {
            return;
        }
        pf_device & pd = pf_dev[id];
        if (pd.latest.empty()) {
            return;
        }
        int need = -1;
        for (int i = 0; i < (int) pd.latest.size(); ++i) {
            const pf_flight & f = pd.latest[i];
            bool needed = false;
            if (f.il == il && std::find(lru.uniq.begin(), lru.uniq.end(), f.expert) != lru.uniq.end()) {
                pf_stats.used++;
                needed = true;
            }
            for (const auto & fl : fills) {
                needed = needed || fl.slot == f.slot;
            }
            if (needed) {
                need = i;
            }
        }
        if (need >= 0) {
            ggml_backend_event_wait(devices[id].backend, pd.latest[need].ev);
            pf_stats.waits++;
        }
        if (need + 1 < (int) pd.latest.size()) {
            pd.older = pd.latest.back().ev; // pd.last stays: still in flight
        } else {
            pd.last = nullptr; // all waited for (the older ones before plan())
        }
        pd.latest.clear();
    }

    // profile format, little endian: "FMCP", u32 version 1, u32 n_layer, u32 n_expert, u64 host expert bytes of all groups,
    // then n_layer*n_expert u64 counts (layer-major)
    void profile_init(const llama_model & model) {
        const char * path = getenv("FLE_MOE_CACHE_PROFILE");
        if (path == nullptr || *path == '\0') {
            return;
        }
        const char * save = getenv("FLE_MOE_CACHE_PROFILE_SAVE");
        prof_path     = path;
        prof_save     = save != nullptr && *save != '\0' && *save != '0';
        prof_n_expert = (int32_t) model.hparams.n_expert;
        for (const group & g : groups) {
            if (g.ref[0]->ne[2] != prof_n_expert) {
                LLAMA_LOG_WARN("[fle-moe-profile] layers with %lld experts, not %d: profile off\n", (long long) g.ref[0]->ne[2], prof_n_expert);
                prof_path.clear();
                prof_save = false;
                return;
            }
            prof_key += g.host_bytes;
        }
        prof_counts.assign(layers.size()*(size_t) prof_n_expert, 0);

        FILE * f = fopen(path, "rb");
        if (f == nullptr) {
            LLAMA_LOG_INFO("[fle-moe-profile] %s not found: cold start%s\n", path, prof_save ? ", recording" : "");
            return;
        }
        char magic[4] = {};
        uint32_t hdr[3] = {};
        uint64_t key = 0;
        std::vector<uint64_t> counts(prof_counts.size());
        const bool ok = fread(magic, 1, 4, f) == 4 && memcmp(magic, "FMCP", 4) == 0 &&
            fread(hdr, sizeof(uint32_t), 3, f) == 3 && hdr[0] == 1 && hdr[1] == layers.size() && hdr[2] == (uint32_t) prof_n_expert &&
            fread(&key, sizeof(key), 1, f) == 1 && key == prof_key &&
            fread(counts.data(), sizeof(uint64_t), counts.size(), f) == counts.size();
        fclose(f);
        if (!ok) {
            LLAMA_LOG_WARN("[fle-moe-profile] %s does not match this model and cache: cold start, the file is not overwritten\n", path);
            prof_path.clear();
            prof_save = false;
            return;
        }
        prof_counts = std::move(counts);

        // per group: the most used experts of its layers fill the slots, the CRF of each grows with its share of the top count
        const int64_t t0 = ggml_time_us();
        size_t n_filled = 0;
        size_t bytes    = 0;
        for (group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            struct cand { uint64_t n; int32_t il; int32_t e; };
            std::vector<cand> cands;
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < prof_n_expert; ++e) {
                    const uint64_t n = prof_counts[(size_t) il*prof_n_expert + e];
                    if (n > 0) {
                        cands.push_back({ n, il, e });
                    }
                }
            }
            std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) {
                return a.n != b.n ? a.n > b.n : (a.il != b.il ? a.il < b.il : a.e < b.e);
            });
            if ((int32_t) cands.size() > g.n_slots) {
                cands.resize(g.n_slots);
            }
            if (cands.empty()) {
                continue;
            }
            const double n_top   = (double) cands.front().n;
            const float  crf_max = 1.0f/(1.0f - std::exp2(-1.0f/moe_cache_lru::crf_half_life));
            moe_cache_lru & lru = g.lru;
            for (size_t i = 0; i < cands.size(); ++i) {
                const cand & c = cands[i];
                const int32_t s = (int32_t) i;
                const layer & l = layers[c.il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t sz = w->nb[2];
                    ggml_backend_tensor_set(g.banks[ip], (const uint8_t *) w->data + (size_t) c.e*sz, (size_t) s*sz, sz);
                    bytes += sz;
                }
                const int32_t key = lru.make_key(c.il, c.e);
                lru.crf[key]      = 1.0f + (crf_max - 1.0f)*(float) ((double) c.n/n_top);
                lru.last_use[key] = 0;
                lru.key_of[s]     = key;
                lru.slot_map[c.il][c.e] = s;
                lru.move(s, lru.class_of(key));
                lru.n_filled++;
                n_filled++;
            }
        }
        LLAMA_LOG_INFO("[fle-moe-profile] %s: %zu experts preloaded (%.2f MiB) in %.2f s%s\n", path, n_filled,
            bytes/1024.0/1024.0, (ggml_time_us() - t0)/1e6, prof_save ? ", recording" : "");
    }

    void profile_count(int32_t il) {
        if (!prof_save) {
            return;
        }
        uint64_t * c = prof_counts.data() + (size_t) il*prof_n_expert;
        for (int32_t e : ids) {
            c[e]++;
        }
    }

    void profile_write() const {
        if (!prof_save || prof_path.empty()) {
            return;
        }
        const std::string tmp = prof_path + ".tmp";
        FILE * f = fopen(tmp.c_str(), "wb");
        if (f == nullptr) {
            LLAMA_LOG_WARN("[fle-moe-profile] cannot write %s\n", tmp.c_str());
            return;
        }
        const uint32_t hdr[4] = { 0, 1, (uint32_t) layers.size(), (uint32_t) prof_n_expert };
        bool ok = fwrite("FMCP", 1, 4, f) == 4 && fwrite(hdr + 1, sizeof(uint32_t), 3, f) == 3 &&
            fwrite(&prof_key, sizeof(prof_key), 1, f) == 1 &&
            fwrite(prof_counts.data(), sizeof(uint64_t), prof_counts.size(), f) == prof_counts.size();
        ok = fclose(f) == 0 && ok;
        if (!ok || std::rename(tmp.c_str(), prof_path.c_str()) != 0) {
            LLAMA_LOG_WARN("[fle-moe-profile] writing %s failed\n", prof_path.c_str());
            return;
        }
        LLAMA_LOG_INFO("[fle-moe-profile] %s written\n", prof_path.c_str());
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        log_stats();
        prefetch_log();
        prefetch_free();
        profile_write();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || groups[layers[il].ig].lent) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        if (it == bindings.end() || groups[layers[it->second.il].ig].lent) {
            return nullptr;
        }
        return it->second.cached;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend || g.lent) {
            return 0;
        }
        if (llama_moe_cache_before_banks != nullptr) {
            llama_moe_cache_before_banks();
        }
        prefetch_wait_all(g.id); // a slot read here may still be written by the side stream

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);
        if (llama_moe_cache_before_banks != nullptr) {
            llama_moe_cache_before_banks();
        }

        // FLE_BASALT_MOE_CACHE: FLE's own graph may change the slots, Basalt mirrors the slot maps again before its next window
        gen++;

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));
        GGML_ASSERT(sel->op == GGML_OP_RESHAPE); // of the [n_expert_used, n_tokens] ids, see build_lookup

        const int32_t n_used = (int32_t) sel->src[0]->ne[0];

        // FLE_MOE_CACHE_PREFETCH: the experts predicted for layer il+1, computed with the selected experts (see build_lookup)
        ggml_tensor * pred = nullptr;
        if (pf_k > 0 && (size_t) il < pf_graph.size() && pf_graph[il].sel == sel && pf_graph[il].pred != nullptr &&
                ggml_nelements(sel) <= 8*n_expert_used) {
            pred = pf_graph[il].pred;
            for (int i = 0; i < n_nodes && pred != nullptr; ++i) {
                const ggml_tensor * node = ggml_graph_node(graph, i);
                if (node == pred || node == pred->view_src) {
                    pred = nullptr; // not computed yet, no prediction for this ubatch
                }
            }
        }

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        if (pred != nullptr) {
            pf_ids.resize(ggml_nelements(pred));
            ggml_backend_tensor_get_async(backend, pred, pf_ids.data(), 0, ggml_nbytes(pred));
        }
        ggml_backend_synchronize(backend);

        // FLE_MOE_CACHE_PREFETCH: uploads of the side stream that this layer reads or replaces must end first, as events on the
        // main stream (no host sync): the older rounds now, the latest one after plan() (prefetch_wait_needed)
        prefetch_wait_older(g.id);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }
        if (ids.size() <= (size_t) 8*n_expert_used) {
            profile_count(il); // decode and draft verification, as stats_small
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        // without a CPU part in this graph no miss may read a zero slot (n_cpu is 0 then, and the admission needs n_zero > 0)
        if (!g.lru.plan(il, ids.data(), ids.size(), sel->src[0]->ne[1], n_used, has_cpu ? n_zero : 0, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }
        prefetch_wait_needed(g.id, il, g.lru);

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                i += n;
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        // FLE_MOE_CACHE_PREFETCH: after the uploads of this layer, so that they go first; the slots of this plan are kept
        if (pred != nullptr && pred->ne[0] >= pf_k && (size_t) il + 1 < layers.size() && layers[il + 1].ig == l.ig) {
            prefetch_upload(g.id, il, il + 1, pred->ne[1], pred->ne[0]);
        }

        return true;
    }

    void prefetch_log() const {
        if (pf_stats.rounds == 0) {
            return;
        }
        const pf_counts & s = pf_stats;
        LLAMA_LOG_INFO("[fle-moe-cache-prefetch] %zu predictions: %zu experts predicted, %zu of them cached, %zu uploaded (%.2f MiB), "
            "%zu of these used by the next layer (%.1f%%), main stream waited in %zu callbacks\n", s.rounds, s.predicted, s.cached,
            s.uploaded, s.bytes/1024.0/1024.0, s.used, s.uploaded > 0 ? 100.0*s.used/s.uploaded : 0.0, s.waits);
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        for (const group & g : groups) {
            if (!g.lru.pass_of.empty()) {
                LLAMA_LOG_INFO("llama_moe_cache: [fle-moe-admit] %zu layers: %zu misses admitted, %zu pass-through, %zu pass-through admitted by a hit\n",
                    g.layers.size(), g.lru.n_admit, g.lru.n_pass, g.lru.n_promote);
            }
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (lend_bytes > 0) {
            const lend_counts & s = lend_stats;
            LLAMA_LOG_INFO("llama_moe_cache: [fle-lend] %zu lends, %zu groups, %.2f MiB lent; %zu slots refilled in %.1f ms; %zu groups shrunk, %zu returns failed\n",
                s.n, s.groups, s.bytes/1024.0/1024.0, s.slots, s.ms, s.shrunk, s.failed);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
        size_t lend_bytes) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, lend_bytes)) {
}

bool llama_moe_cache::lend_enabled() const {
    return pimpl->lend_bytes > 0;
}

size_t llama_moe_cache::lend_size(ggml_backend_t backend) const {
    return pimpl->lend_size(backend);
}

size_t llama_moe_cache::lend(ggml_backend_t backend, size_t bytes) {
    return pimpl->lend(backend, bytes);
}

void llama_moe_cache::lend_return() {
    pimpl->lend_return();
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts,
        ggml_tensor * router_in) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id(ctx0, experts, b, selected_experts))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    // FLE_MOE_CACHE_PREFETCH (Marble V5b): the ranking of the experts of layer il+1 by its router, applied to the expert input of
    // layer il, for decode and draft verification. Built before the lookup, so it is computed in the split before it and the
    // copy callback reads it with the selected experts (one sync). It feeds nothing in the graph: the outputs do not change.
    ggml_tensor * pred = nullptr;
    if (pimpl->pf_k > 0 && router_in != nullptr && (size_t) il < pimpl->pf_gate_next.size() && pimpl->pf_gate_next[il] != nullptr &&
            selected_experts->ne[1] <= 8 && ggml_is_contiguous(router_in) && router_in->ne[0] == pimpl->pf_gate_next[il]->ne[0] &&
            ggml_nelements(router_in) == router_in->ne[0]*selected_experts->ne[1]) {
        ggml_tensor * x      = ggml_reshape_2d(ctx0, router_in, router_in->ne[0], selected_experts->ne[1]);
        ggml_tensor * logits = ggml_mul_mat(ctx0, pimpl->pf_gate_next[il], x); // [n_expert, n_tokens]
        ggml_tensor * rank   = ggml_argsort(ctx0, logits, GGML_SORT_ORDER_DESC); // [n_expert, n_tokens], read in full: no cont of a view
        if (ggml_backend_supports_op(pimpl->backend(il), logits) && ggml_backend_supports_op(pimpl->backend(il), rank)) {
            ggml_backend_sched_set_tensor_backend(g.sched, logits, pimpl->backend(il));
            ggml_backend_sched_set_tensor_backend(g.sched, rank, pimpl->backend(il));
            ggml_format_name(rank, "fle_moe_pred-%d", il);
            ggml_build_forward_expand(g.gf, rank);
            pred = rank;
        }
    }
    if ((size_t) il < pimpl->pf_graph.size()) {
        pimpl->pf_graph[il] = { ids, pred };
    }

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data,
        ggml_tensor * weights, ggml_tensor ** cpu_sum) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr && pimpl->hybrid && pimpl->hybrid_reduce && weights != nullptr && cpu_sum != nullptr &&
            g.backend_cpu != nullptr) {
        // FLE_MOE_HYBRID_REDUCE: hits and shared expert first; the CPU part weights and sums its misses itself (on the CPU), so only
        // [n_embd, n_tokens] goes to the device instead of [n_embd, n_expert_used, n_tokens]. The sum over the experts of a token
        // is then hits + misses instead of one sum in expert order: a different rounding where a token has misses on the CPU.
        ggml_build_forward_expand(g.gf, experts);
        if (g.fle_early_extra != nullptr) {
            ggml_build_forward_expand(g.gf, g.fle_early_extra);
        }
        g.fle_early_extra = nullptr;
        ggml_context * ctx0 = g.ctx0;
        ggml_tensor * ex = build(cur, selected_experts, lookup.cpu_ids, false, user_data); // [n_embd, n_expert_used, n_tokens], zero for the hits
        ggml_tensor * w  = ggml_mul(ctx0, ex, weights);
        ggml_tensor * p  = ggml_cont(ctx0, ggml_permute(ctx0, w, 1, 0, 2, 3)); // [n_expert_used, n_embd, n_tokens]
        ggml_tensor * s  = ggml_sum_rows(ctx0, p);                             // [1, n_embd, n_tokens], in expert order
        ggml_tensor * r  = ggml_reshape_2d(ctx0, s, ex->ne[0], ex->ne[2]);
        for (ggml_tensor * t : { w, p, s, r }) {
            ggml_backend_sched_set_tensor_backend(g.sched, t, g.backend_cpu);
        }
        g.cb(r, "ffn_moe_cpu_sum", lookup.il);
        *cpu_sum = r;
        return experts;
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        // FLE_MOE_HYBRID: the device work of the layer that does not need the routed experts (the shared expert) goes behind
        // the hits too, so the device has it to compute while the CPU computes the misses
        if (pimpl->hybrid && g.fle_early_extra != nullptr) {
            ggml_build_forward_expand(g.gf, g.fle_early_extra);
        }
        g.fle_early_extra = nullptr;
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

bool llama_moe_cache::hybrid() const {
    return pimpl->hybrid;
}

void (*llama_moe_cache_before_banks)() = nullptr;

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

// FLE_BASALT_MOE_CACHE (Marble MoE, 14.12.): Basalt's decode reads the cached experts from the banks and stages its misses
// into slots itself (on the device); FLE's LRU stays the owner of the slots and learns Basalt's fills after each window

int32_t llama_moe_cache::basalt_slot_words() const {
    int32_t n = 0;
    for (const auto & g : pimpl->groups) {
        n += g.n_slots;
    }
    return n;
}

bool llama_moe_cache::basalt_layer(int32_t il, llama_moe_cache_basalt_layer & out) const {
    const auto & P = *pimpl;
    if (il < 0 || (size_t) il >= P.layers.size() || P.layers[il].ig < 0 || P.n_zero != 0) {
        return false; // not cached, or misses on the CPU (zero slots): not for Basalt
    }
    const auto & l = P.layers[il];
    const auto & g = P.groups[l.ig];
    if (g.n_slots <= 0 || g.lent || l.experts.size() != 3 || g.banks.size() != 3) {
        return false; // a fused gate_up tensor, no slots or lent (FLE_UBATCH_LEND)
    }
    out = {};
    for (size_t ip = 0; ip < 3; ++ip) {
        const ggml_tensor * t = l.experts[ip];
        const char * name = ggml_get_name(t);
        int k = -1;
        if (std::strstr(name, "ffn_gate_exps") != nullptr) {
            k = 0;
        } else if (std::strstr(name, "ffn_up_exps") != nullptr) {
            k = 1;
        } else if (std::strstr(name, "ffn_down_exps") != nullptr) {
            k = 2;
        }
        const ggml_tensor * b = g.banks[ip];
        if (k < 0 || out.host[k] != nullptr || b == nullptr || b->data == nullptr || b->type != t->type || b->nb[2] != t->nb[2] ||
                b->ne[0] != t->ne[0] || b->ne[1] != t->ne[1] || b->ne[2] < g.n_slots) {
            return false;
        }
        out.host[k] = t;
        out.bank[k] = b;
    }
    out.group   = l.ig;
    out.n_slots = g.n_slots;
    out.own_off = 0;
    for (int32_t ig = 0; ig < l.ig; ++ig) {
        out.own_off += P.groups[ig].n_slots;
    }
    return true;
}

void llama_moe_cache::basalt_export(int32_t * res, int32_t n_layer, int32_t n_expert, int32_t * own) const {
    const auto & P = *pimpl;
    for (int32_t il = 0; il < n_layer; ++il) {
        int32_t * r = res + (size_t) il*n_expert;
        for (int32_t e = 0; e < n_expert; ++e) {
            r[e] = -1;
        }
        if ((size_t) il >= P.layers.size() || P.layers[il].ig < 0) {
            continue;
        }
        const auto & lru = P.groups[P.layers[il].ig].lru;
        const int32_t * sm = lru.slot_map[il];
        if (sm == nullptr || lru.n_expert != n_expert) {
            continue;
        }
        for (int32_t e = 0; e < n_expert; ++e) {
            r[e] = sm[e] < lru.n_slots ? sm[e] : -1;
        }
    }
    int32_t off = 0;
    for (const auto & g : P.groups) {
        for (int32_t s = 0; s < g.n_slots; ++s) {
            own[off + s] = g.lru.key_of[s];
        }
        off += g.n_slots;
    }
}

void llama_moe_cache::basalt_assign(int32_t key, int32_t slot_word) {
    auto & P = *pimpl;
    int32_t off = 0;
    for (auto & g : P.groups) {
        if (slot_word < off + g.n_slots) {
            auto & lru = g.lru;
            const int32_t s  = slot_word - off;
            const int32_t il = lru.key_layer(key);
            const int32_t e  = lru.key_expert(key);
            GGML_ASSERT(s >= 0 && il >= 0 && (size_t) il < lru.slot_map.size() && lru.slot_map[il] != nullptr && e >= 0 && e < lru.n_expert);
            const int32_t old = lru.key_of[s];
            if (old == key) {
                return;
            }
            if (old >= 0) {
                lru.slot_map[lru.key_layer(old)][lru.key_expert(old)] = lru.empty;
            } else {
                lru.n_filled++;
            }
            if (lru.slot_map[il][e] < lru.n_slots && lru.slot_map[il][e] != s) {
                lru.key_of[lru.slot_map[il][e]] = -1; // cannot happen: Basalt stages only experts it does not hold
            }
            lru.key_of[s] = key;
            lru.slot_map[il][e] = s;
            lru.use(il, key);
            lru.move(s, lru.class_of(key));
            if (!lru.pass_of.empty()) {
                lru.pass_of[s] = 0; // Basalt chose the slot itself (CLOCK); its admission is not FLE's to judge
            }
            P.basalt_fills++;
            return;
        }
        off += g.n_slots;
    }
    GGML_ABORT("basalt_assign: slot %d out of range", slot_word);
}

uint64_t llama_moe_cache::basalt_generation() const {
    return pimpl->gen;
}

size_t llama_moe_cache::basalt_fills() const {
    return pimpl->basalt_fills;
}

llama_moe_cache_stats llama_moe_cache::get_stats() const {
    // the counters are written by the thread that decodes, read them from that thread (between two decodes)
    llama_moe_cache_stats res;
    res.hits           = pimpl->stats_small.hits   + pimpl->stats_large.hits;
    res.misses         = pimpl->stats_small.misses + pimpl->stats_large.misses;
    res.misses_cpu     = pimpl->stats_small.cpu    + pimpl->stats_large.cpu;
    res.uploaded_bytes = pimpl->stats_small.bytes  + pimpl->stats_large.bytes;
    res.copied_experts = pimpl->stats_copy.hits;
    res.copied_bytes   = pimpl->stats_copy.bytes;
    return res;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    for (const auto & g : pimpl->groups) {
        if (g.buf) {
            res[ggml_backend_buffer_get_type(g.buf.get())] += g.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
