// fle_basalt.h - C interface of libfle-basalt.so (Basalt's Qwen4 decode kernels, built as an optional shared library).
//
// FLE only: this header and the library are loaded with dlopen() when FLE_BASALT=1 (src/fle-basalt.cpp); nothing in
// libllama / libggml-cuda links against them.  No ggml or llama types cross this interface.
//
// Step S0 (scaffold): version, init (checks the geometry, sets Basalt's active shape to Qwen4-35B-A3B), shutdown,
// invalidate and a real self-test that runs one Basalt kernel (native_quantize_q8_1).  window / commit / handover
// are stubs that return FLE_BASALT_E_NOT_IMPL: they must never be taken for "worked".
//
// Basalt code in the library: MIT, Copyright (c) 2026 Jesus Gulfo (originated in Strata, MIT); one section from NInfer
// (Apache-2.0).  See NOTICE-basalt.md.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLE_BASALT_API_VERSION 12  // 12: fle_basalt_prompt_args::n_save ... embd_id, fle_basalt_mtp_rows_args::embd_type / embd_id, fle_basalt_caps, 11: fle_basalt_prompt_args::n_rows_max / host_pinned, 10: prefill stage 1b (fle_basalt_prompt_run), 2: S2a shadow functions, 3: S2b replace functions, 4: S4 windows (fle_basalt_window_run / _commit, rs_replay cells), 5: S5 q8_0 cells (fle_basalt_cells::rot), 6: S6 FLE_BASALT_E_WAIT, 7: V2 MTP draft layer, 8: V2c draft rows (mtp_vocab / mtp_catchup / mtp_step), 9: V2f window candidates and bundled head (fle_basalt_window_step_args::n_cand / kopf)

enum {
    FLE_BASALT_OK          =  0,
    FLE_BASALT_E_ARG       = -1,  // bad argument
    FLE_BASALT_E_SHAPE     = -2,  // geometry is not Qwen4-35B-A3B (Basalt's kA3b shape)
    FLE_BASALT_E_NOT_IMPL  = -3,  // not built yet (stub of step S0)
    FLE_BASALT_E_CUDA      = -4,  // CUDA error
    FLE_BASALT_E_SELFTEST  = -5,  // the self-test found a wrong result
    FLE_BASALT_E_STATE     = -6,  // wrong order of calls
    FLE_BASALT_E_WAIT      = -7,  // S6: a window of fle_basalt_window_run hit a wait_abort (a CTA got no SM in time) in every attempt (rolled back and rerun up to
                                  // FLE_BASALT_WAIT_RETRY times); it is rolled back, the arena holds the state at its position (write-back or drop are both valid)
};

typedef struct fle_basalt_ctx fle_basalt_ctx;   // opaque

// Geometry of the model; must equal Basalt's kA3b = {embd 2048, heads 16, gdn_v 32, idx_dim 128, ff 512, lr 256}.
typedef struct fle_basalt_hparams {
    int32_t n_embd;         // 2048
    int32_t n_head;         // 16 attention query heads (head width 256)
    int32_t n_gdn_v_head;   // 32 GDN value heads
    int32_t n_idx_dim;      // 128 indexer head width
    int32_t n_ff_exp;       // 512 routed / shared expert width
    int32_t n_hc_lowrank;   // 256 hyper-connection low rank
    int32_t n_layer;        // 40 (trunk)
    int32_t n_expert;       // 256
    int32_t n_expert_used;  // 8
} fle_basalt_hparams;

// FLE's loaded tensors (step S1): a table of device pointers, Tess names as in the GGUF ("blk.0.attn_qkv_gate.weight", "token_embd.weight", ...).
// `data` = ggml_tensor::data on the GPU the library works on (checked), `type` = ggml_type, `ne` = ggml_tensor::ne, `nbytes` = ggml_nbytes.
// The library copies the table, not the tensors; pointers must stay valid until fle_basalt_shutdown.
typedef struct fle_basalt_tensor {
    const char* name;
    const void* data;
    int32_t     type;
    int32_t     reserved;
    int64_t     ne[4];
    uint64_t    nbytes;
} fle_basalt_tensor;

typedef struct fle_basalt_model_ptrs {
    const fle_basalt_tensor* tensors;
    int64_t                  n_tensors;
} fle_basalt_model_ptrs;

// Marble MoE (FLE_BASALT_MOE_CACHE=1, 14.12.2026): Basalt's decode with the experts of FLE's MoE cache, no API version change.
// The tensor table then carries, besides the host experts of the cached layers ("blk.N.ffn_{gate,up,down}_exps.weight", data = page-locked
// host memory, read by the device), extra entries:
//   "fle.moecache.ctl"           data = this block in page-locked host memory (FLE writes it, the library reads it on the host), nbytes its size
//   "fle.moecache.blk.N.gate"    data = the device bank of the layer's group (slot s at data + s * nb[2] of the host tensor), type = ggml type,
//                                ne = { own_off (first slot word of the group), n_slots, group, 1 }
//   "fle.moecache.blk.N.up" / ".down"   the same for up and down
// The library keeps a device mirror (res [n_layer][n_expert] = slot or -1, own [slot word] = key il * n_expert + e or -1) and stages each
// miss itself on the device (CLOCK over the slots of the group, the experts the layer selects stay): copy of the expert from the host
// into the slot, then the plan reads it as a hit.  It reports each fill in `log` after the window; FLE applies them to its LRU.
// `gen` > `gen_seen`: FLE's own graph changed the slots, the library mirrors res_src / own_src before its next window.
#define FLE_BASALT_MOECACHE_MAGIC 0x434d4c46u   // "FLMC"
typedef struct fle_basalt_moecache_ctl {
    uint32_t magic;
    uint32_t n_layer;          // rows of res_src (40)
    uint32_t n_expert;         // 256
    uint32_t n_slot_words;     // entries of own_src
    uint32_t log_cap;          // entries of log (pairs)
    uint32_t gen;              // FLE: bumped after res_src / own_src were written
    uint32_t gen_seen;         // library: gen of the last mirror
    uint32_t log_n;            // library: fills of the last window (FLE sets 0 after applying them)
    uint32_t log_over;         // library: more fills than log_cap (FLE mirrors again)
    uint32_t stage_err;        // library: a miss found no slot (the plan of that layer is empty, the window is wrong)
    uint32_t n_stage_total;    // library: all fills so far
    uint32_t reserved[5];      // [FLE_BASALT_MOECACHE_LENT], [FLE_BASALT_MOECACHE_ASKS], rest 0
    // then: int32 res_src[n_layer * n_expert], int32 own_src[n_slot_words], int32 log[log_cap][2] = { key, slot word }
} fle_basalt_moecache_ctl;
#define FLE_BASALT_MOECACHE_LENT 0   // library: that many slots lend their memory to the prompt chain (FLE_BASALT_PROMPT_LEIHE); the slot maps do not show it
#define FLE_BASALT_MOECACHE_ASKS 1   // FLE: 1 = it calls fle_basalt_banks_return before its own graph reads or writes a bank while [FLE_BASALT_MOECACHE_LENT] is not 0

// Marble V5c, Basalt side (FLE_BASALT_MOE_HYBRID=1 with FLE_BASALT_MOE_CACHE=1, 14.12.2026), LOSSY: a miss of a cached layer that is used by at
// most `max_rows` rows of the window (0 = any) is not staged over the bus but computed by FLE's CPU pool from the host experts.
//   "fle.moehybrid.box"  data = this box in page-locked mapped host memory, nbytes its size
// The device writes one job per layer that has CPU entries (ent = entry index t * 8 + k, eid = expert, x = the layer's expert input rows
// [n_tok][n_embd]), then seq_post (a device counter, so it works in a CUDA graph); FLE's pool computes gate / up / SwiGLU / down per entry,
// writes out[q][n_embd], then seq_done = seq_post.  Before the combine the device copies those rows into its own rows of the entries and the
// combine sums them in the same order as hits.  One job at a time.  No answer within timeout_us: plan error word 3 (FLE stops).
// Layout after the header: int32 ent[max_ent], int32 eid[max_ent], float x[max_tok][n_embd], float out[max_ent][n_embd].
#define FLE_BASALT_MOEHYBRID_MAGIC 0x484d4c46u   // "FLMH"
#define FLE_BASALT_MOEHYBRID_HDR 192
#define FLE_BASALT_MOEHYBRID_MAX_ENT 64          // 8 tokens x top-8
typedef struct fle_basalt_moehybrid_box {
    uint32_t magic;
    uint32_t n_embd;             // FLE: width of x and out rows
    uint32_t max_tok;            // FLE: rows of x (>= 8)
    uint32_t max_ent;            // FLE: entries of ent / eid / out (FLE_BASALT_MOEHYBRID_MAX_ENT)
    uint32_t max_rows;           // FLE: a miss of more rows is staged as before (0 = every miss on the CPU)
    uint32_t timeout_us;         // FLE: the device gives up after this
    uint32_t reserved0[10];
    volatile uint32_t seq_post;  // device: number of the job (written last), own 64-byte line
    uint32_t il;                 // device: layer
    uint32_t n_tok;              // device: rows of x
    uint32_t n_ent;              // device: entries
    uint32_t reserved1[12];
    volatile uint32_t seq_done;  // FLE: number of the job whose rows are in out
    uint32_t reserved2[15];
} fle_basalt_moehybrid_box;
#ifdef __cplusplus
static_assert(sizeof(fle_basalt_moehybrid_box) == FLE_BASALT_MOEHYBRID_HDR, "fle_basalt_moehybrid_box: header size");
#endif

// The window of one decode call (T = 1..8 tokens of one sequence).
typedef struct fle_basalt_window_args {
    int32_t        n_tok;       // T, 1..8
    const int32_t* tok;         // device [T]
    const int32_t* pos;         // device [T]
    const float*   ple_embd;    // device, PLE rows (FLE's own PLE input)
    const int32_t* out_ids;     // device [n_out] rows whose logits are wanted
    int32_t        n_out;
    float*         logits_dst;  // device [n_out][n_vocab]
    float*         h_dst;       // device [rows][n_embd * 4] (h_nextn rows), may be NULL
    void*          stream;      // cudaStream_t FLE computes on
} fle_basalt_window_args;

int         fle_basalt_api_version(void);                       // FLE_BASALT_API_VERSION of the library
const char* fle_basalt_version(void);                           // text, e.g. "fle-basalt 0.1.0-s0 (Basalt 07bf510c)"

// Real self-test on device `gpu`: starts Basalt's native_quantize_q8_1 on a test vector and checks the blocks.
// msg (may be NULL) receives a one-line result.  Returns FLE_BASALT_OK or an error code.
int         fle_basalt_selftest(int gpu, char* msg, size_t msg_len);

// init sets Basalt's active shape to kA3bShape (active_shape_index_ref() = kA3bShape; otherwise Basalt's dispatch
// kernels silently compute with Flash-Next widths) and verifies it.
int         fle_basalt_init(const fle_basalt_hparams* hp, const fle_basalt_model_ptrs* mp, int64_t n_cells, int gpu,
                            fle_basalt_ctx** out);
void        fle_basalt_shutdown(fle_basalt_ctx* ctx);

// Step S1: with a tensor table, fle_basalt_init builds Basalt's weights from FLE's tensors (dense Q8_0/F32/BF16 and the stacked experts in place;
// hc8, router, shexp gate, beta/alpha, PLE converted into new device memory).  On failure it returns an error and fle_basalt_last_error() says why.
const char* fle_basalt_last_error(void);
int         fle_basalt_weights_report(fle_basalt_ctx* ctx, char* buf, size_t n);              // device memory by item, text
int         fle_basalt_mem_info(int gpu, uint64_t* free_bytes, uint64_t* total_bytes);        // cudaMemGetInfo
// Checks (tests/test-fle-basalt-weights.cpp): layer 0 once (T = 1, position 0, state zero) with dumps in the M1 reference format;
// native_expert_grouped parity of the blob layout against FLE's stacked tensors for layer `il`.
int         fle_basalt_check_layer0(fle_basalt_ctx* ctx, int32_t token, const char* out_dir, char* msg, size_t msg_len);
int         fle_basalt_check_expert_parity(fle_basalt_ctx* ctx, int il, char* msg, size_t msg_len);

// V2 (Marble): the MTP draft layer.  fle_basalt_mtp_init builds it from the DRAFT model's tensor table (blk.40.* with nextn.*, output.weight,
// token_embd.weight; same GPU as fle_basalt_init): hc8 from Q8_0 (lossless) or F16, eh_proj split into its e and h halves, router F32 -> BF16, the
// Q8_0 experts stacked in place.  fle_basalt_check_mtp: hc8 from Q8_0 against the hc8 rule applied to the dequantized values (host), expert parity
// blob vs stacked, and the routed experts against a host reference (dequantized Q8_0, float activations).
int         fle_basalt_mtp_init(fle_basalt_ctx* ctx, const fle_basalt_model_ptrs* draft);
int         fle_basalt_check_mtp(fle_basalt_ctx* ctx, char* msg, size_t msg_len);
// (fle_basalt_mtp_shadow_step: below fle_basalt_cells)

// Step S2a (shadow mode, FLE_BASALT=schatten): Basalt computes every decode step T = 1 from FLE's cell state and FLE's embedding / PLE rows and returns its
// logits; FLE compares them with its own and never uses them.  Device pointers below belong to FLE and are only READ (and only between the calls).
//
// fle_basalt_cells: the state of ONE sequence as FLE holds it before the step (rs_replay off: cache_s is the current state), cell index = position.
typedef struct fle_basalt_cells {
    int32_t     pos;               // tokens already in the cache = position of the next token
    int32_t     rot;               // S5: Hadamard rotation of FLE's quantized K/V cells (attn_rot): bit 0 K per head (256 x 256), bit 1 V in blocks of 64; 0 for f16
    const void* s[40];             // GDN layers: cache_s row of the sequence, F32 [32][128][128] = [h][c][r]; NULL for QSA layers
    const void* r[40];             // GDN layers: cache_r row, F32 [8192][3]
    const void* k[40];             // QSA layers: cache_k_l<il>, f16 or (S5) q8_0, cell 0 first; NULL for GDN layers
    const void* v[40];             // QSA layers: cache_v_l<il>, f16 or q8_0 (not transposed)
    const void* idx[40];           // QSA layers: cache_idx_k_l<il>, f16 or q8_0 [raw 128 | pooled 128] per cell (never rotated)
    int64_t     kv_row_bytes;      // byte stride of a K/V cell row (f16 1024, q8_0 544)
    int64_t     idx_row_bytes;     // byte stride of an indexer cell row (f16 512, q8_0 272)
    const void* ple_hist;          // cache_ple_r_l1 row, F32 [73728] = 9 rows x 8192
    int32_t     replay;            // S4: 1 = rs_replay layout: r[il] is [column][8192] with 3 + n_pend columns and ple_hist [column][8192] with 9 + n_pend columns, the committed window in the first columns
    int32_t     reserved2;
} fle_basalt_cells;

// V2b (Marble): the MTP draft layer for n_rows rows next to FLE's ggml draft graph (shadow: reads the draft context's q8_0 rows, writes nothing).  Needs the main arena.
typedef struct fle_basalt_mtp_shadow_args {
    int32_t             n_rows;       // 1..8
    int32_t             reserved;
    const int32_t*      pos;          // host [n_rows]: positions of the rows (cell = position)
    const float*        embd;         // host [n_rows][2048]: embedding rows of the rows' tokens (the draft file's token_embd)
    const float* const* h_rows;       // host [n_rows]: device pointers to the input h rows (8192 floats each, FLE's draft graph input)
    fle_basalt_cells    cells;        // the draft context: k[0] / v[0] / idx[0] = layer 40's rows (q8_0), kv_row_bytes, idx_row_bytes, rot
    float*              logits;       // host [n_rows][248320] out (full head, no shortlist)
    float*              h_out;        // host [n_rows][8192] out: R after the layer (FLE's h_nextn)
} fle_basalt_mtp_shadow_args;
int         fle_basalt_mtp_shadow_step(fle_basalt_ctx* ctx, fle_basalt_mtp_shadow_args* args);

// V2c (Marble, FLE_BASALT_MTP=1): the draft context's ubatches on Basalt's kernels instead of FLE's ggml graph (memory bookkeeping stays FLE's).  Basalt writes the draft cells
// (q8_0, layer 40) in place, so FLE's graph can take over any ubatch; the layer's indexer state follows the positions (commit of the catch-up window at the next step, undo of a
// chain at the next catch-up, else a rebuild from the cells).  Needs the main arena.
typedef struct fle_basalt_mtp_rows_args {
    int32_t             n_rows;         // catch-up 1..8, step 1
    int32_t             rebuild;        // 1: the draft cells changed outside Basalt since its last call (FLE's graph computed a draft ubatch): rebuild the indexer state first
    const int32_t*      pos;            // host [n_rows]: consecutive positions (cell = position)
    const float*        embd;           // host [n_rows][2048]: embedding rows of the tokens (the draft file's token_embd)
    const float* const* h_rows;         // host [n_rows]: device pointers to the input h rows (8192 floats each)
    fle_basalt_cells    cells;          // the draft context: k[0] / v[0] / idx[0] = layer 40's q8_0 rows, kv_row_bytes, idx_row_bytes, rot
    float*              logits_dev;     // step: device [n_vocab] out (shortlist values at their token ids, -inf elsewhere; full head without a shortlist); catch-up: NULL
    int64_t             logits_stride;  // step: floats of the row (>= 248320)
    float*              h_dev;          // step: device [8192] out: R after the layer (FLE's h_nextn); catch-up: NULL
    int32_t             n_chain;        // V2c-B, step: > 1 = the whole greedy chain of n_chain drafts on the device (shortlist argmax, smallest id on a tie; token fed back
                                        // without the host); rows pos[0] + 1 .. pos[0] + n_chain - 1 are computed and their cells written like FLE's later draft steps
    int32_t*            chain_tokens;   // V2c-B, host [n_chain] out: the drafts (the first = argmax of the logits row above); untouched when the chain did not run
    // FLE_WURF (fle_wurf.h): wurf_inv_td > 0: draft i = argmax(logit * wurf_inv_td + Gumbel(seed, wurf_n + i, id)) instead of the argmax
    float               wurf_inv_td;
    uint64_t            wurf_seed;
    uint64_t            wurf_n;         // index of the first drafted token (generated tokens of the request so far)
    float*              chain_feat;     // host [n_chain][FLE_WURF_FEAT] out
    // early stop: asked after every draft but the last (feat of the k drafts so far); 0 = the chain ends here.  NULL: always the whole chain
    // the k drafts themselves stand in front of feat, in the same host block: ((const int32_t*) feat)[-16 + i] (FLE_KONTEXT_KOPIE reads them)
    int32_t           (*chain_weiter)(const float* feat, int32_t k);
    int32_t*            chain_got;      // host out: drafts of the chain (<= n_chain)
    // API 12, fle_basalt_mtp_prompt only
    uint64_t            embd_id;        // != 0: embd points into the rows a fle_basalt_prompt_run call named so: those still on the device are not uploaded again
    int32_t             embd_type;      // 0 = F32, 1 = BF16 rows
    int32_t             token_p1;       // step: the row's token id + 1, 0 = not named (FLE_BASALT_FRUEH: is the row launched ahead this one?)
} fle_basalt_mtp_rows_args;
int         fle_basalt_mtp_vocab_add(fle_basalt_ctx* ctx, const int32_t* ids, int32_t k);   // FLE_MTP_VOCAB_KONTEXT: tokens of the context join the shortlist (known ones are skipped, the oldest leave when full)
int         fle_basalt_mtp_vocab(fle_basalt_ctx* ctx, const void* w_dev, const int32_t* ids_dev, int32_t n, int32_t w_type);   // FLE's shortlist head in place (n = 0: full head)
int         fle_basalt_mtp_catchup(fle_basalt_ctx* ctx, const fle_basalt_mtp_rows_args* args);
int         fle_basalt_mtp_step(fle_basalt_ctx* ctx, const fle_basalt_mtp_rows_args* args);
// Prefill (API 10): a draft-context prompt ubatch (n_rows > 8, no outputs) on the library's prompt chain: K / V and indexer rows of the draft layer, its indexer state
// committed to pos[0] + n_rows.  FLE_BASALT_E_NOT_IMPL: no prompt chain (FLE's graph computes the ubatch).
int         fle_basalt_mtp_prompt(fle_basalt_ctx* ctx, const fle_basalt_mtp_rows_args* args);

typedef struct fle_basalt_step_args {
    int32_t      pos;              // position of the token (= cells.pos of the hand-over)
    int32_t      token;
    const float* embd;             // host F32 [2048]: FLE's embedding row of the token
    const float* ple_embd;         // host F32 [2048]: FLE's PLE row (n-gram heads gathered and scaled)
    float*       logits;           // host F32 [n_vocab]: Basalt's logits (output)
    int32_t      n_vocab;          // 248320
    int32_t      plan_err;         // output: expert-plan error word of the last layer (0 = ok)
    double       ms_step;          // output: wall time of the step
    float*       logits_dev;       // S2b: device F32 [n_vocab] on the library's GPU: the logits are copied there (and `logits` is not used when it is set); NULL: host `logits`
} fle_basalt_step_args;

// Copies FLE's state into Basalt's arena (arena is created on the first call, `n_cells` of fle_basalt_init cells) and waits for it.
int         fle_basalt_shadow_handover(fle_basalt_ctx* ctx, const fle_basalt_cells* cells);
// One decode step T = 1 on the arena of the last hand-over (which it consumes: the next step needs a new hand-over).
int         fle_basalt_shadow_step(fle_basalt_ctx* ctx, fle_basalt_step_args* args);
int         fle_basalt_shadow_stats(fle_basalt_ctx* ctx, char* buf, size_t n);
// The hand-over kernels against host references, bit for bit (no model needed).
int         fle_basalt_check_handover(int gpu, char* msg, size_t msg_len);

// Step S2b (FLE_BASALT=1, replace mode): Basalt computes the decode step INSTEAD of FLE's graph and owns the sequence state (GDN, conv, PLE history; K/V and indexer in its own pools).
//   fle_basalt_shadow_handover   as above: FLE -> Basalt (the arena then holds the state for `cells->pos` tokens);
//   fle_basalt_replace_step      the step as fle_basalt_shadow_step, but the arena stays valid (next position = pos + 1), the logits can go to a device pointer and
//                                the new K/V rows, the indexer raw key and (when a block closes) the pooled key are also written into FLE's f16 cells (the pointers
//                                of the last hand-over, cell index = position), so FLE's KV / indexer stay current;
//   fle_basalt_replace_writeback Basalt -> FLE: GDN state (transposed back), conv history and PLE history of layer 1 into the rows `cells` points to (must be writable
//                                device memory); afterwards the arena is no longer valid (the next step needs a hand-over).
int         fle_basalt_replace_step(fle_basalt_ctx* ctx, fle_basalt_step_args* args);
int         fle_basalt_replace_writeback(fle_basalt_ctx* ctx, const fle_basalt_cells* cells);

// Step S4 (windows).  One call computes n_rows = 1..8 rows of one sequence from the arena's valid position `pos`:
//   n_rows = 1: the in-place step of S2b (valid position + 1);
//   n_rows > 1: a window.  GDN state, conv and PLE history are NOT advanced, K/V pools, the indexer (with its tail snapshot) and FLE's f16 cells are written for every row.  The window stays
//               open until fle_basalt_window_commit(n_keep) replays the first n_keep rows (0..n_rows) into the state.  valid position = pos + n_keep afterwards.
// Logits and h rows (the hyper-connection residual rows [4 * 2048] = FLE's h_nextn rows, after the last layer) come out for the rows n_out0 .. n_rows-1 (the rows before it are rows FLE left pending).
typedef struct fle_basalt_window_step_args {
    int32_t      pos;               // position of the first row (must equal the arena's valid position)
    int32_t      n_rows;            // 1..8
    int32_t      n_out0;            // first output row
    int32_t      n_vocab;           // 248320
    const float* embd;              // host F32 [n_rows][2048]: FLE's embedding rows
    const float* ple_embd;          // host F32 [n_rows][2048]: FLE's PLE rows
    float*       logits_dev;        // device F32 [n_rows - n_out0][n_vocab] (FLE's logits tensor)
    float*       h_rows[2][8];      // optional device destinations of the h rows (F32 [8192] each, output row j in h_rows[d][j]); NULL = not written
    int32_t      plan_err;          // out
    int32_t      n_logits;          // in (FLE_BASALT_PROMPT, S0): 0 = logits of all output rows as before; k > 0 = only the last k rows go to logits_dev;
                                    //     -1 = none (logits_dev may be NULL).  The h rows are written for all output rows either way.
    double       ms_step;           // out
    // V2f (API 9).  Both 0 = the window runs exactly as in API 8.
    int32_t        n_cand;          // in: 0 = off; 1..FLE_BASALT_CAND_MAX: the top-n_cand candidates of every output row are built on the device (order: logit descending, the
                                    //     smaller token id first on equal logits, -0 == +0: the order of FLE_SAMPLE_TOPK's host scan) and read back into pinned host memory
    int32_t        kopf;            // in: 1 = bundled head: step / pos rows, embedding and PLE rows and the position word go up in ONE copy from the library's pinned staging
                                    //     (a scatter kernel places them), without a host wait before the chain is launched; 0 = four uploads and a wait as before
    const int32_t* cand;            // out (n_cand > 0): the library's pinned host memory, valid until the next window_run.  Output row j at cand + j * cand_stride:
                                    //     words [0, n_cand) token ids, words [FLE_BASALT_CAND_MAX, FLE_BASALT_CAND_MAX + n_cand) the logits (float bits, bit-identical to the
                                    //     logits row), word [2 * FLE_BASALT_CAND_MAX] = 1 when the row holds a NaN (its list is not valid: read the whole row)
    int32_t        cand_stride;     // out: int32 words per output row
    // FLE_BASALT_FRUEH (FLE_BASALT_CAPS_FRUEH): 0 = the whole window; 1 = launch it and return: the next call with 0 and the same rows waits for this one and fills the outputs
    // (every other entry of the library drops it first: rolled back as a commit with n_keep = 0).  Needs n_cand, kopf and the two-stage head (logits_dev is not written and may be
    // NULL), n_rows > 1, n_out0 = 0; FLE_BASALT_E_NOT_IMPL: nothing was launched.  2 = drop a launched window (nothing else is read)
    int32_t        frueh;
} fle_basalt_window_step_args;
#define FLE_BASALT_CAND_MAX 64
int         fle_basalt_window_run(fle_basalt_ctx* ctx, fle_basalt_window_step_args* args);
int         fle_basalt_window_commit(fle_basalt_ctx* ctx, int32_t n_keep);
// FLE_BASALT_VHEAD=1: a window with n_cand > 0 computes only the lists' logits exactly and leaves logits_dev unwritten.  This writes the whole rows (the bits of the plain head) of
// the last window's output rows to logits_dev [n_rows - n_out0][n_vocab]; callable until the next window_run / replace_step.  1 = nothing to do (logits_dev already got whole rows).
int         fle_basalt_window_rows(fle_basalt_ctx* ctx, float* logits_dev);
// FLE_BASALT_FRUEH: called right after a window was launched with frueh = 1.  Behind that window, without the host: the card draws what the host will draw (the k best, the nucleus,
// the temperature, the noise of fle_wurf.h), the draft layer's catch-up runs for the window's rows, then the layer of the next draft row at the place and with the token the card
// expects.  fle_basalt_mtp_catchup and fle_basalt_mtp_step take these over when FLE's rows, position and token are the expected ones; otherwise they compute theirs as before.
// The host's draw alone decides the text.  FLE_BASALT_E_NOT_IMPL: nothing was launched (the draft layer's state, the shortlist or the sampler do not fit).
typedef struct fle_basalt_vorgriff_args {
    int32_t             n_rows;         // rows of the launched window, 2..8
    int32_t             pos;            // its first position
    const int32_t*      tokens;         // host [n_rows]: its tokens: the sampled one, then the drafts
    const float*        embd;           // host F32 [n_rows][2048]: their embedding rows in the draft file
    const float*        h0;             // host F32 [8192]: the target's h row in front of the first token
    const float*        h_rows;         // device F32 [n_rows][8192]: where the window writes its h rows, one behind the other
    fle_basalt_cells    cells;          // the draft context, as in fle_basalt_mtp_rows_args
    int32_t             art;            // 1 = the draw with noise, 2 = the largest logit
    int32_t             top_k;          // 1 .. min(n_cand of the window, 32)
    float               top_p, temp;
    uint64_t            seed, n;        // fle_wurf.h: index of the token that the window's first row decides
} fle_basalt_vorgriff_args;
int         fle_basalt_vorgriff(fle_basalt_ctx* ctx, const fle_basalt_vorgriff_args* args);
// test aid: the indexer state (tail, dead, pooled rows 0..n_pos/4+1, block_pos) of the QSA layers, GDN state + conv per GDN layer, PLE history, as host floats; returns the count or an error
int64_t     fle_basalt_state_digest(fle_basalt_ctx* ctx, float* out, int64_t cap, int32_t n_pos);

// Prefill stage 1b (API 10, FLE_BASALT_PROMPT=2): a prompt ubatch of n_rows rows of one sequence over all its rows at once (Basalt v0.10's prompt kernels, fle_prompt.cu),
// from the arena's valid position `pos`; the arena advances by n_rows (no window stays open).  FLE's q8_0 cells of the rows >= n_out0 are written (the rows before it are
// rows FLE left pending: recomputed for the state, their cells stay FLE's), the h rows of those rows go to h_dev[d] (row j of the outputs at h_dev[d] + h_idx[d][j] * h_ld[d],
// h_idx NULL: j), the logits of the LAST row to logits_dev.  FLE_BASALT_E_NOT_IMPL: the chain does not take this model (the arena is untouched: use the windows).
typedef struct fle_basalt_prompt_args {
    int32_t        pos;             // position of row 0 (the arena's valid position)
    int32_t        n_rows;          // >= 1
    int32_t        n_out0;          // 0 <= n_out0 < n_rows
    int32_t        n_vocab;         // 248320
    const float*   embd;            // host F32 [n_rows][2048]
    const float*   ple_embd;        // host F32 [n_rows][2048]
    float*         logits_dev;      // device F32 [n_vocab]: the last row's logits; NULL = none
    float*         h_dev[2];        // device destinations of the h rows (F32 [8192] a row); NULL = none
    int64_t        h_ld[2];         // bytes from one destination row to the next
    const int32_t* h_idx[2];        // host [n_rows - n_out0]: destination row of output row j; NULL = j
    int32_t        plan_err;        // out
    int32_t        logits_all;      // in: 1 = logits_dev is [n_rows - n_out0][n_vocab]: the logits of every output row (teacher-forced evaluation); 0 = the last row's
    double         ms_step;         // out
    int          (*ple_ready)(void* user);   // in, optional: the library calls it once before it first reads ple_embd (the caller may still be filling the rows while the
    void*          ple_user;                 //     first layer runs); 0 = the rows are complete.  NULL: ple_embd is complete at the call
    int32_t        n_rows_max;      // in: the most rows a call will bring (sizes the chain's buffers at the first call); 0 = unknown (4096)
    int32_t        host_pinned;     // in: 1 = embd and ple_embd are page-locked host memory (cudaHostAlloc) and stay valid until the call returns; 0 = pageable
    // API 12.  All 0 / NULL: the call runs as in API 11.  fle_basalt_caps() says which of them the library serves.
    // Checkpoints inside the rows (FLE_PROMPT_SCHNITTFREI): the recurrence state after the rows [0, save_rows[k]) goes to host memory while the chain runs on.  The recurrences end a
    // slice at such a row, exactly as if the call had been cut there.  Complete when the call returns.  K / V and indexer cells are addressed by position and need nothing.
    int32_t        n_save;          // in: states to save
    int32_t        embd_type;       // in: type of embd and ple_embd: 0 = F32, 1 = BF16 rows [n_rows][2048], rounded like the chain does (to nearest, ties to even)
    const int32_t* save_rows;       // in, host [n_save]: strictly ascending, 1 .. n_rows
    const fle_basalt_cells* save_cells;      // in, host [n_save]: where state k goes: s[il] and r[il] of the GDN layers and ple_hist are PAGE-LOCKED HOST rows in the layout of the
                                             //     write-back (replay: only the 3 / 9 committed columns are written, the pending ones stay as they are); the other fields are not read
    void         (*save_ready)(void* user, int32_t k);   // in, optional: called once before anything is written to state k (its memory may still be read by another thread until then)
    void*          save_user;
    uint64_t       embd_id;         // in: != 0 names the embedding rows of this call: a call with the same id finds them on the device (next_embd, fle_basalt_mtp_prompt).  0 = no name
    // the embedding rows of the NEXT call, uploaded while this one computes: asked once after the last launch.  Returns page-locked rows (type embd_type), their number and their id,
    // valid until this call returns, or NULL: none
    const void*  (*next_embd)(void* user, int32_t* n_rows, uint64_t* id);
    void*          next_user;
} fle_basalt_prompt_args;
int         fle_basalt_prompt_run(fle_basalt_ctx* ctx, fle_basalt_prompt_args* args);
#define FLE_BASALT_CAPS_SAVE 1      // n_save
#define FLE_BASALT_CAPS_BF16 2      // embd_type = 1 (fle_basalt_prompt_args and fle_basalt_mtp_rows_args of fle_basalt_mtp_prompt)
#define FLE_BASALT_CAPS_NEXT 4      // next_embd
#define FLE_BASALT_CAPS_EMBD_ID 8   // fle_basalt_mtp_rows_args::embd_id
#define FLE_BASALT_CAPS_FRUEH 16    // fle_basalt_window_step_args::frueh, fle_basalt_vorgriff
int         fle_basalt_caps(void);  // the FLE_BASALT_CAPS_* the library serves
int         fle_basalt_banks_return(fle_basalt_ctx* ctx);   // the lent slots of FLE's MoE cache hold their experts again (waits); nothing lent: returns at once

// Stubs of S0 (FLE_BASALT_E_NOT_IMPL):
int         fle_basalt_window(fle_basalt_ctx* ctx, const fle_basalt_window_args* args);
int         fle_basalt_commit(fle_basalt_ctx* ctx, int32_t n_keep);
int         fle_basalt_handover_in(fle_basalt_ctx* ctx, int32_t seq, int32_t pos);
int         fle_basalt_handover_out(fle_basalt_ctx* ctx, int32_t seq, int32_t pos);
int         fle_basalt_invalidate(fle_basalt_ctx* ctx, int32_t from_pos);   // OK in S0 (nothing to invalidate)

// Function pointer types for the loader.
typedef int         (*fle_basalt_api_version_t)(void);
typedef const char* (*fle_basalt_version_t)(void);
typedef int         (*fle_basalt_selftest_t)(int, char*, size_t);
typedef int         (*fle_basalt_init_t)(const fle_basalt_hparams*, const fle_basalt_model_ptrs*, int64_t, int, fle_basalt_ctx**);
typedef void        (*fle_basalt_shutdown_t)(fle_basalt_ctx*);
typedef int         (*fle_basalt_window_t)(fle_basalt_ctx*, const fle_basalt_window_args*);
typedef int         (*fle_basalt_commit_t)(fle_basalt_ctx*, int32_t);
typedef int         (*fle_basalt_handover_t)(fle_basalt_ctx*, int32_t, int32_t);
typedef int         (*fle_basalt_invalidate_t)(fle_basalt_ctx*, int32_t);
typedef int         (*fle_basalt_shadow_handover_t)(fle_basalt_ctx*, const fle_basalt_cells*);
typedef int         (*fle_basalt_shadow_step_t)(fle_basalt_ctx*, fle_basalt_step_args*);
typedef int         (*fle_basalt_shadow_stats_t)(fle_basalt_ctx*, char*, size_t);
typedef int         (*fle_basalt_check_handover_t)(int, char*, size_t);
typedef int         (*fle_basalt_replace_step_t)(fle_basalt_ctx*, fle_basalt_step_args*);
typedef int         (*fle_basalt_replace_writeback_t)(fle_basalt_ctx*, const fle_basalt_cells*);
typedef const char* (*fle_basalt_last_error_t)(void);
typedef int         (*fle_basalt_window_run_t)(fle_basalt_ctx*, fle_basalt_window_step_args*);
typedef int         (*fle_basalt_window_commit_t)(fle_basalt_ctx*, int32_t);
typedef int         (*fle_basalt_window_rows_t)(fle_basalt_ctx*, float*);
typedef int64_t     (*fle_basalt_state_digest_t)(fle_basalt_ctx*, float*, int64_t, int32_t);
typedef int         (*fle_basalt_prompt_run_t)(fle_basalt_ctx*, fle_basalt_prompt_args*);
typedef int         (*fle_basalt_caps_t)(void);
typedef int         (*fle_basalt_banks_return_t)(fle_basalt_ctx*);
typedef int         (*fle_basalt_mtp_prompt_t)(fle_basalt_ctx*, const fle_basalt_mtp_rows_args*);
typedef int         (*fle_basalt_vorgriff_t)(fle_basalt_ctx*, const fle_basalt_vorgriff_args*);

#ifdef __cplusplus
}
#endif
