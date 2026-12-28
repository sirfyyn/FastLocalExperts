#pragma once

#include "ggml-backend.h"
#include "llama.h" // llama_moe_cache_stats

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// FLE_BASALT_PROMPT_LEIHE: called before FLE's own graph reads or writes a bank of the cache (fle-basalt-shadow.cpp sets it: Basalt's prompt chain may have borrowed slots); nullptr: nobody borrows
extern void (*llama_moe_cache_before_banks)();

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

// a cached layer as Basalt's decode reads it (FLE_BASALT_MOE_CACHE): index 0 gate, 1 up, 2 down
struct llama_moe_cache_basalt_layer {
    const ggml_tensor * bank[3] = {}; // device banks of the group, slot s at data + s*nb[2]
    const ggml_tensor * host[3] = {}; // host experts of the layer, expert e at data + e*nb[2]
    int32_t group   = -1;
    int32_t n_slots = 0;
    int32_t own_off = 0;              // first slot word of the group
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // lend_bytes > 0 (FLE_UBATCH_LEND): the cache of each device keeps at least this many bytes in lend groups
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
            size_t lend_bytes = 0);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    //    router_in (optional, FLE_MOE_CACHE_PREFETCH): the expert input [n_embd, n_tokens], from which the router of the next layer
    //    predicts its experts so that they are uploaded on a side stream while this layer computes (Marble V5b)
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts,
            ggml_tensor * router_in = nullptr) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data,
            ggml_tensor * weights = nullptr, ggml_tensor ** cpu_sum = nullptr) const;
    //    FLE_MOE_HYBRID_REDUCE (Marble V5c): with weights [1, n_expert_used, n_tokens] and cpu_sum, the result holds the hits only and
    //    *cpu_sum [n_embd, n_tokens] the weighted sum of the misses computed on the CPU, not yet in the graph: the caller sums the
    //    hits first and then adds *cpu_sum, so the device sums the hits while the CPU computes (*cpu_sum stays nullptr otherwise)

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // FLE_MOE_HYBRID (Marble V5c): the CPU computes the misses of small ubatches while the device computes the hits
    bool hybrid() const;

    // the counters that are logged on exit, summed over the layers (see llama_moe_cache_get_stats)
    llama_moe_cache_stats get_stats() const;

    // FLE_BASALT_MOE_CACHE (Marble MoE): Basalt's decode reads the experts of a cached layer from the banks of its group and
    // stages its misses into slots on the device. Slot words number the slots of all groups in group order.
    // false if layer il is not cached or not in a form Basalt reads (fused gate_up, misses on the CPU)
    bool basalt_layer(int32_t il, llama_moe_cache_basalt_layer & out) const;
    int32_t basalt_slot_words() const;
    // res [n_layer*n_expert]: slot of each expert or -1; own [basalt_slot_words()]: key (il*n_expert + e) of each slot or -1
    void basalt_export(int32_t * res, int32_t n_layer, int32_t n_expert, int32_t * own) const;
    // Basalt put expert key into slot word slot_word (evicting its previous expert)
    void basalt_assign(int32_t key, int32_t slot_word);
    // changes with every plan of FLE's own graph: Basalt mirrors the slot maps again when it changed
    uint64_t basalt_generation() const;
    size_t basalt_fills() const;

    // FLE_UBATCH_LEND (Marble, ubatch lend of the MoE line, default off): the trailing layers of each group form lend
    // groups with their own banks and buffer (constructor: lend_bytes > 0). For a large ubatch the context frees their banks
    // (lend), the large compute buffer takes the memory, and lend_return() allocates and refills them from the host before
    // the next small ubatch. Lossless: only where the experts are held changes. Large ubatches do not read the cache, they
    // only copy cached experts (copy_experts), so a lent group costs prefill bus time, not a result.
    bool   lend_enabled() const;
    size_t lend_size(ggml_backend_t backend) const;   // bytes of the lend groups of the device of backend
    size_t lend(ggml_backend_t backend, size_t bytes); // frees lend groups of that device until bytes are freed, returns the bytes freed
    void   lend_return();                             // allocates and refills every lent group (smaller if the memory is short)

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
