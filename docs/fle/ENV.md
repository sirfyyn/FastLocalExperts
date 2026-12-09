# FLE environment variables (v1.5.1)

v1.5.1 turns four measured switches on by default: `FLE_RS_VIEW`, `FLE_SAMPLE_TOPK`, `FLE_CKPT_PRAEFIX` (shortest prefix
now 4096 tokens) and `FLE_CACHE_LOAD_PIN`. `FLE_<NAME>=0` turns one off, `FLE_DEFAULTS=0` turns all four off (the
v1.5.0 behaviour without variables); `=1` still works. The server logs the active set at start (`FLE defaults: …`).
Where the tables below say "off by default" for these four, read "on" from v1.5.1 ([release notes](RELEASE-v1.5.1.md)).

v1.5.0 is v1.4.1 plus Qwen4 (architecture `qwen4exp`: Qwen4-35B-A3B and the dense Qwen4 models) from upstream (#33380,
#33626), Qwen's reference chat encoder and the switches in [Qwen4](#qwen4-v150) below. Two of them act without a
variable, both only on Qwen4 paths: the reference encoder, for Qwen4 models with their own chat template, and penalties in
MTP drafts (`--spec-type draft-mtp`) of requests that use repetition, frequency or presence penalties. Everything else is
as in v1.4.1; Kate and Katy run unchanged.

v1.4.0 moves the dense line onto upstream llama.cpp v1.1.0 (`171527522`). Upstream's own Gated DeltaNet replay (#31669)
replaces `FLE_RS_WINDOW` and `FLE_GDN_REPLAY`, which are ignored from v1.4.0; every other variable works as in v1.3.1.

v1.3.1 adds the prefix checkpoint (`FLE_CKPT_PRAEFIX`, `FLE_CACHE_LOAD_PIN`), `FLE_MMVQ_MAX`, upstream's rotated K/V order in
the flash-attention kernel (#32407, always on) and partial-vocabulary DSpine heads. Everything else is as in v1.3.0.

v1.3.0 is FLE's dense line: upstream llama.cpp `344846b4f` (2026-10-30) plus the changes that run Katy and Kate
(Qwen3.8-27B fine-tunes with Gated DeltaNet layers) with the DSpine draft head. Every change listed here is off unless
its variable is set; with none set, the engine behaves like upstream at the same commit, except for the n-gram table
(see `--spec-type ngram-mod` below) and the DSpine model type, which upstream cannot load.

The MoE switches of v1.2.x (`FLE_MOE_*`, expert store, split experts, `--moe-expert-cache*`, `/fle/status`) are **not**
part of v1.3.0. For DeepSeek V4.1 Flash, Rin and Qwen3.8-Flash-Next use
[v1.2.6](https://github.com/sirfyyn/FastLocalExperts/tree/v1.2.6) and its
[ENV.md](https://github.com/sirfyyn/FastLocalExperts/blob/v1.2.6/docs/fle/ENV.md).

The run IDs (k28, k30, ...) are the paired A-B-B-A measurements in the Kate/Katy report (Appendix C); all were measured
on one RTX PRO 4500 Blackwell (32 GB) with Katy (IQ4_XS) and the DSpine b16 head, n-max 15.

## Verify rounds in hybrid models

From **v1.4.0** the two switches below have no effect and are ignored: upstream llama.cpp v1.1.0 replays the accepted
tokens through the Gated DeltaNet state on its own (#31669, automatic for Qwen3.5/3.8 with a draft model), so FLE's own
window and replay were removed when the dense line moved onto v1.1.0. Their rows describe v1.3.x.

| Variable | Default | What it does | Measured |
|---|---|---|---|
| `FLE_RS_WINDOW` | off | The short causal convolution in front of each Gated DeltaNet layer keeps its last inputs as a window addressed by an index input, so rolling a rejected draft back moves the index instead of copying buffers. Needs `--parallel 1`. Prints one line at start saying whether it took effect. | +1.2 % (+1.1…+1.3), k28; recurrent state 35.6 instead of 90 MiB; bit-identical on 30 of 30 tasks |
| `FLE_GDN_REPLAY` | off | Needs `FLE_RS_WINDOW`. Instead of one recurrent-state snapshot per drafted position, a verify round keeps one saved level and replays the accepted tokens through the DeltaNet update. Only layers on CUDA; layers on the CPU keep snapshots. | +4.6 % (+4.5…+4.7) over the window, k30; recurrent state 348 instead of 2,340 MiB; bit-identical 30/30. With less VRAM the freed memory matters more: +23.7 % at 20 GB (k32), +16.6 % at 16 GB (k33) |
| `FLE_RS_SEQ` | off | `<n>`: deeper recurrent rollback than the draft model needs, so n-gram drafts of up to n tokens roll back through the recurrent state instead of a checkpoint. In v1.4.0 it raises upstream's `n_rs_seq`. | v1.4.0, Kate, `FLE_RS_SEQ=32` with n-gram drafts up to 32: decode −2.6 % (−5.7…+0.1), acceptance −6.2 % (4 seeds, 96 paired runs); not in the production setup |
| `FLE_RS_VIEW` | off | v1.4.1: with one sequence and one recurrent-state cell (`--parallel 1`), the Gated DeltaNet layers read their convolution and recurrent state through a view instead of gathering row 0 into a copy, two kernels less per layer and forward pass. Without the conditions it does nothing. | v1.4.1, Kate, agent tasks: decode +1.0 % (+0.9…+1.1), acceptance unchanged, outputs identical on 24 of 24 tasks in both seeds (2 seeds, 48 paired runs); in production since 2 Dec 2026 |

## Speculative decoding

| Variable / flag | Default | What it does | Measured |
|---|---|---|---|
| DSpine model type | - | Loads DSpine block-diffusion draft heads (for example `tencent/Qwen3.8-27B-DSpine-b16` as GGUF) with `--spec-type draft-dflash -md <head>.gguf`. Adds the GGUF conversion in `conversion/qwen.py`. | DSpine b16, n-max 15: +34.4 % (+25.9…+43.2) over DFlash2, k6; +19.0 % at temperature 1.0, k7 |
| `--spec-type ngram-mod` | - | FLE's n-gram table v2: tagged buckets (4 ways), age-based replacement instead of the global reset at 25 % occupancy, same flags as upstream. **Always active with `ngram-mod`**, there is no switch back to upstream's table. | +19.8 % with a pre-warmed table at temperature 1.0, k10 |
| `FLE_NGRAM_MOD_FILE` | off | `<file>`: the n-gram table is loaded from this file at start (warm start) and saved to it in the background (written to `<file>.tmp`, then renamed). A file for another `n_match` or size is ignored. A warm table makes benchmark runs depend on what ran before: measure with a cold or frozen table. | - |
| `FLE_DRAFT_TEMP` | 1 | Factor on the target's temperature for the draft head's own sampling with `--spec-draft-sampling probabilistic`. | 0.7: +3.5 % (−3.3…+11.4), unclear, k44/k66 |
| `FLE_DFT_ROLLBACK` | off | `1`: after every verify round, remove the rows of rejected positions from the draft head's KV cache (after upstream PR #32045). | −0.5 %, noise, k65 |
| `LLAMA_DFLASH_DEV` | off | Upstream #31506 (cherry-picked): copy the hidden features for DFlash/DSpine with device copies instead of through the host. Stays on the host path while `FLE_MITSCHNITT` records. | +0.8 %, noise, k64 |
| `FLE_MITSCHNITT` | off | `<file>`: records the target's hidden states and verify outcomes of accepted rows for training a draft head on your own traffic (format in `common/speculative.cpp`). A path that cannot be opened is reported and the server runs without recording. **Records your prompts' hidden states: only use it on traffic you may store.** | −1.7 % (−1.8…−1.6) while recording, k39 |
| `FLE_MITSCHNITT_ALLES` | off | With `FLE_MITSCHNITT`: also write rows of chunks without a verify step (prefill). | - |
| `FLE_MITSCHNITT_MAX_GB` | off | With `FLE_MITSCHNITT`: stop recording when the file reaches this size. | - |

## Prompt cache and checkpoints (v1.3.1)

Hybrid models (Gated DeltaNet) cannot roll their recurrent state back token by token; when a long prompt changes late,
the server can only continue from a context checkpoint before the change. The checkpoints live in a ring
(`--ctx-checkpoints`), and the one at the end of the unchanged system prompt is the oldest and goes first.

| Variable | Default | What it does | Measured |
|---|---|---|---|
| `FLE_CKPT_PRAEFIX` | off | `1`: creates one checkpoint at the end of the leading system messages (the tool list included, as Qwen templates put it there) and pins it: the ring does not evict it and it does not count against `--ctx-checkpoints`. The state lives in host RAM, one checkpoint per slot. Logs `FLE_CKPT_PRAEFIX: pinned` when it is set. | Agent that compacts its history, first turn after a compaction: 51,448 → 33,494 tokens recomputed, prefill 40.8 → 28.8 s (Katy, 32-layer test model on a 16 GB card); answers identical with and without the switch |
| `FLE_CKPT_PRAEFIX_MIN` | 256 | Shortest prefix (tokens) worth a pinned checkpoint. We run 4096. | - |
| `FLE_CACHE_LOAD_PIN` | off | `1`: the RAM prompt cache (`--cache-ram`) normally skips a stored prompt that shares less than 25 % of its length with the new one. With this switch such a prompt is still loaded if it carries a pinned prefix checkpoint inside the shared part, so the slot continues there instead of recomputing everything. Only useful together with `FLE_CKPT_PRAEFIX`. | needed for the saving above when another client used the slot in between |
| `FLE_CACHE_LOAD_MIN_TOKENS` | 4096 | With `FLE_CACHE_LOAD_PIN`: the pinned checkpoint must be at least this long. | - |

## Sampler

| Variable | Default | What it does | Measured |
|---|---|---|---|
| `FLE_SAMPLE_TOPK` | off | `1`: when no sampler before top-k needs the full vocabulary (no penalties, no DRY, no logit bias, no mirostat, top-k between 1 and 128), build only the top-k candidates in one pass over the logits, skipping blocks of 64 whose maximum is below the current k-th best. A grammar still checks the drawn token and falls back to the full list on rejection; while a reasoning budget forces tokens, the full list is used. | Decode +2.6 % (+1.9…+3.1) agent, +2.2 % (+1.6…+3.2) code, k77; host time per 16-wide verify round 0.82 → 0.29 ms; outputs bit-identical, tool calls included |
| `FLE_SAMPLE_ZEIT` | off | `<n>`: log where the sampler's host time goes, every n calls (diagnostics). | - |
| `FLE_RUNDEN_ZEIT` | off | `1`: log the host time per verify round, averaged over 200 rounds (`<n>` > 1: every n rounds). Diagnostics. | - |

## CUDA

| Variable | Default | What it does | Measured |
|---|---|---|---|
| `FLE_GRAPH_FORMEN` | off | `1`: one CUDA graph per batch shape instead of one graph that is rebuilt when the shape changes (draft, verify and prefill alternate). Technique from Infernix. | +0.5 %, noise, k72 |
| `FLE_IQ4_MMA` | off | `1`: Tensor Core verify kernel for IQ4_XS, Q4_K and Q5_K at 9 to 16 columns (weights stay packed, F16 activations, `mma.sync m16n8k16`, cp.async double buffering, deterministic split-K). Technique from Infernix. KLD is slightly better because activations stay in F16. | **slower in decode**: −7.1 % (−15.1…−0.9) agent, k73c; KLD −0.0015 / −0.0004 / −0.0003, k76. Leave off |
| `FLE_IQ4_MMA_Q6` | off | With `FLE_IQ4_MMA`: the same kernel for Q6_K. Slower than the stock path on our card. | - |
| `FLE_MMVQ_MAX` | off | `<n>`: use the mmvq kernel only up to n tokens per batch and mmq above, instead of the tuned per-architecture tables. For tuning verify rounds of a given draft length. | not in the production setup |
| `FLE_GDN_PROLOGUE` | off | `1`: port of llama.cpp PR 33868 (MIT). Per Gated DeltaNet layer, conv-state gather/concat/store + `ssm_conv` + silu run as one kernel (up to 32 tokens), and q/k RMS norm, scale, gate (softplus, a), beta sigmoid are computed inside the `gated_delta_net` kernel (S_v 128, no KDA, token-by-token kernel, with the state/pending stores fused). The nodes are moved next to each other in `graph_optimize` (alloc deps keep the inputs alive). Works for draft verification blocks too (not only one token); mutually exclusive in the graph with `FLE_GDN_FUSE` (E3), which replaces those nodes by custom carriers. Same arithmetic order as the unfused ops, covered by `test-backend-ops` (`SSM_CONV_STATE`, `GDN_PROLOGUE`). | not measured yet (09 Dec 2026); the PR reports tg128 204.5 to 211.4 tok/s (+3.3 %) on Qwen4-35B-A3B Q4_K_M, RTX PRO 6000 |
| `FLE_NORM_Q8` | off | `1`: the fused RMS_NORM*w also writes the q8_1 rows that following quantized matmuls (up to 8 tokens) read, so their separate quantize kernels are skipped (CUDA, scratch via `graph_optimize`), as in llama.cpp PR 34122 (MIT). Same bits as `quantize_q8_1`. | not measured yet (09 Dec 2026); the PR reports +3 % on Qwen3.5-35B-A3B Q8_0 |
| `FLE_MMVQ_SHORT` | off | `1`: dense mmvq with one warp per short row (4 rows per block, up to 8 tokens), for rows that one warp reads in one pass (`ncols_x <= vdr*32/qi*qk`, 256 values for Q8_0), as in ik_llama.cpp PR 3108 (MIT). Not for MUL_MAT_ID or fused gate/bias. Same dot products and reduction order, covered by `test-backend-ops`. | not measured yet (09 Dec 2026); the PR reports tg128 70.4 to 75.3 tok/s (+6.9 %) on Qwen4-35B-A3B Q4_K_M, GB10 |
| rotated K/V order (v1.3.1) | always on | Upstream PR #32407 (Gaurav Garg): with multi-stage loading, concurrent CUDA blocks of the flash-attention kernel walk the K/V blocks in a rotated order so they share them in L2. Not a switch. | agent +3.7 %, code ±0 (temperature 0, cold n-gram table, Kate); outputs identical; `test-backend-ops -o FLASH_ATTN_EXT` 4040/4040 |
| partial-vocabulary DSpine head (v1.3.1) | - | A DSpine head whose output matrix covers only part of the vocabulary (with a `d2t` map, as in EAGLE-3 heads) now works with the lattice step: the step takes its rows from the target model's full output matrix. | head cut to Kate's 65,536 most frequent output tokens (99.76 % of them): agent +1.5 %, code +2.7 % (Kate) |

## Qwen4 (v1.5.0)

Measured on Qwen4-35B-A3B in our own quants (mix-down5, mix-down5-hc16, mix-ramp-g23-hc16) on one RTX PRO 4500 Blackwell
(32 GB), agent tasks at temperature 1.0, MTP head (Q8_0) with one draft token, 163,840 tokens of f16 KV cache; confirmed
gains are paired A-B-B-A runs, "sieve" values are single passes.

| Variable | Default | What it does | Measured |
|---|---|---|---|
| `FLE_QWEN4_ENCODER` | on for Qwen4 chat templates | Chat requests without media get their prompt as token ids from Qwen's reference encoder (`encoding_qwen4.py`, rebuilt in `common/chat-qwen4.cpp`) instead of the Jinja compatibility template: the same text, but control-token texts inside data (files, tool results, system text) stay text instead of becoming control tokens. On by default when the model is `qwen4exp`, runs without `--chat-template` and carries Qwen4's own template; `0` turns it off, `1` forces it on. Per request: `"fle_qwen4_encoder": true` or `false`. Requests with images keep the Jinja/mtmd path. The server logs the choice at start. | `tools/qwen4-encode` against the Python reference: 47 of 47 cases identical. 192 agent requests: tool target 0.411 against 0.402, text target 0.379 against 0.381, no measurable quality difference |
| `FLE_QWEN4_ENCODER_DUMP` | off | `<file>`: append the encoder's token ids per request (diagnostics). | - |
| `FLE_MTP_VOCAB` | off | `<file>`: a token list, most frequent first; the MTP head computes its logits over the first `FLE_MTP_VOCAB_N` tokens only. Drafts can then only propose those tokens; the main model still decides every token, so outputs do not change. | 32,768 tokens from the model's own outputs: decode +6.1 % (+5.5…+6.8), outputs identical on 24 of 24 tasks; together with `FLE_SAMPLE_TOPK=1` +7.1 % (+6.5…+7.7) |
| `FLE_MTP_VOCAB_N` | whole list | Number of tokens taken from the list. | 16,384 was slower than 32,768 in the sieve (187.9 against 191.0 tok/s) |
| `FLE_MTP_ARGMAX` | on with `FLE_MTP_VOCAB` | `1`: greedy MTP draft in one pass over the logits instead of the top-k sampler chain; only when `--spec-draft-p-min` ≤ 0 and drafts are not rejection-sampled. `0` turns it off. | alone +0.7 %, within noise |
| `FLE_MTP_PENALTIES` (alias `FLE_MTP_STRAFEN`) | on | MTP drafts apply the request's repetition, frequency and presence penalties to the draft logits too, so a draft no longer proposes a token the main path is about to penalize. Does nothing for requests without penalties; `0` restores v1.4.1. | from Rhea; not measured on Qwen4-35B-A3B |
| `FLE_PREFILL_LEAN` (alias `FLE_PREFILL_SCHLANK`) | off | `1`: the MTP draft context reserves with a physical ubatch of `FLE_MTP_UBATCH` instead of the target's `-ub`; otherwise its compute buffer grows with a large `-ub`, unseen by `-fit`. | Rhea's MTP head at `-ub 4096`: 361 instead of 2,888 MiB; not measured on Qwen4-35B-A3B |
| `FLE_MTP_UBATCH` | 512 | Physical ubatch of the MTP context with `FLE_PREFILL_LEAN`. | - |
| `FLE_HC_LR` | off | `1`: compute the low-rank projection of the hyper-connections as two fused operations (`ggml_fle_hc_lr_a`, `ggml_fle_hc_lr_b`, CPU and CUDA, covered by `test-backend-ops`). | **slower**: 150.9 against 177.1 tok/s in the sieve. Leave off |
| `FLE_DFLASH_HCMIX` | off | `1`: a DFlash draft head reads the block input of each tapped layer (the mixed rows after the hyper-connection read and the PLE), as Basalt and SGLang do, instead of the mean of the raw streams. | RadixArk's DFlash2 head for Qwen4-35B-A3B, 8 draft tokens: acceptance 0.129 → 0.252, 116.3 → 167.9 tok/s; MTP with one draft token stays ahead at 170.9 |
| `FLE_ABLATION` | off | `<file>`: removes a direction (for example the refusal direction) from every write into the residual stream at run time: embedding, attention and FFN outputs, the PLE injection and the MTP block. Raw float32 with `n_embd` values (one direction) or `(n_layer + 1) × n_embd` (slot 0 = embedding). Equals orthogonalizing the output weights, at any quantization, so directions can be compared without a new GGUF. Without it the graph has no extra node. | direction of layer 12, strength 1.5, layers 6–39: harmful validation prompts refused 3 of 32 (English) and 0 of 16 (German); KL divergence +0.009 to +0.016 per text |
| `FLE_ABLATION_LAYERS` | all | `a-b`: only layers a to b (one direction; `a = 0` includes the embedding). | - |
| `FLE_ABLATION_SCALE` | 1.0 | Strength: 0 off, below 1 partial. | - |
| `FLE_ABLATION_MTP` | on | `0`: leave the MTP block out. | - |
| `FLE_ABLATION_INIT` | off | `1`: create the nodes without a file; `llama_fle_ablation_set()` (used by `tools/fle-ablation`) sets the direction between decodes. | - |

## What we run

Tess (Qwen4-35B-A3B, our quant mix-ramp-g23-hc16, recipe v0.2 on the v1.5.0 source since 5 December 2026):
`FLE_MTP_VOCAB=<token list> FLE_MTP_VOCAB_N=32768 FLE_SAMPLE_TOPK=1`, the code-tuned MTP head
(beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP, Q8_0) with `--spec-type draft-mtp --spec-draft-n-max 3`, `-b 1024 -ub 1024`, f16 KV
cache, 163,840 tokens of context, vision projector loaded, the reference encoder on by default: 229.3 tok/s decode on agent
tasks at temperature 1.0 (Qwen's own MTP head with one draft token: 188.0).

Kate in production (v1.4.0, since 1 December 2026): `LLAMA_DFLASH_DEV=1 FLE_SAMPLE_TOPK=1 FLE_CKPT_PRAEFIX=1
FLE_CKPT_PRAEFIX_MIN=4096 FLE_CACHE_LOAD_PIN=1`, `--spec-draft-sampling probabilistic`, `--spec-ngram-mod-n-max 15`,
f16 KV cache. Before v1.4.0 also `FLE_RS_WINDOW=1 FLE_GDN_REPLAY=1`. A persistent n-gram table (`FLE_NGRAM_MOD_FILE`)
gave nothing measurable on agent tasks (−0.1 %, 1 December 2026). The command line is in the [README](../../README.md#kate-and-katy).
