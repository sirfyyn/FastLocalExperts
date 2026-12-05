# FLE v1.5.0 (release notes)

> Commit, workflow run and checksums are filled in from the build.

Portable binary packages of the FLE engine, built from source by GitHub Actions from commit `{{PENDING: sha8}}`, the
tagged commit. The workflow is [`fle-binaries.yml`](https://github.com/sirfyyn/FastLocalExperts/blob/v1.5.0/.github/workflows/fle-binaries.yml),
run `{{PENDING}}`.

The easiest way to run this release is [**FLE Link**](https://flelink.run), the desktop app for FLE: it installs the
engine, picks the recipe and sets the flags ([source](https://github.com/sirfyyn/flelink)). The recipe for Tess is
`{{PENDING: recipe}}`.

## What changed since v1.4.1

v1.5.0 is v1.4.1 plus Qwen4. It runs Tess, our quant of Qwen4-35B-A3B, and is the source we test Tess with since
5 December 2026, apart from source comments (translated to English) and the files that only the public repository
carries. Kate and Katy run unchanged.

| Change | Switch | Effect |
|---|---|---|
| **Qwen4 from upstream**: Qwen4-35B-A3B (MoE with hyper-connections, sparse-attention indexer, the PLE table in its own file via `--ple`, MTP head) and the dense Qwen4 models, cherry-picked from llama.cpp #33380 and #33626 | - | Qwen4-35B-A3B on one 32 GB card at 229.3 tok/s (below) |
| **Qwen's reference chat encoder**: the prompt of chat requests without media comes as token ids from a C++ rebuild of `encoding_qwen4.py`, so control-token texts inside data (files, tool results) stay text | on for Qwen4 chat templates; `FLE_QWEN4_ENCODER=0` turns it off | identical to the Python reference in 47 of 47 cases; quality unchanged over 192 agent requests |
| **MTP vocabulary**: the MTP head computes its logits over the most frequent tokens only | `FLE_MTP_VOCAB`, `FLE_MTP_VOCAB_N` | decode +6.1 % (+5.5…+6.8) with 32,768 tokens, outputs identical |
| greedy MTP draft without the sampler chain | `FLE_MTP_ARGMAX` (on with `FLE_MTP_VOCAB`) | +0.7 %, within noise |
| penalties in MTP drafts | on; `FLE_MTP_PENALTIES=0` turns it off | only requests that use penalties |
| lean MTP context for large `-ub` | `FLE_PREFILL_LEAN`, `FLE_MTP_UBATCH` | not measured on Qwen4 |
| fused low-rank hyper-connections | `FLE_HC_LR` | slower on Qwen4-35B-A3B, leave off |
| DFlash tap after the hyper-connection mix | `FLE_DFLASH_HCMIX` | RadixArk's DFlash2 head 116.3 → 167.9 tok/s; MTP stays ahead |
| run-time abliteration, `tools/fle-ablation` | `FLE_ABLATION`, `FLE_ABLATION_*` | compare refusal directions without a new GGUF |

**Measured on Tess** (one RTX PRO 4500 Blackwell 32 GB, our quant mix-ramp-g23-hc16 at 22.95 GiB, 163,840 tokens of
f16 KV cache, vision projector loaded, `-b 1024 -ub 1024`, agent tasks at temperature 1.0, paired A-B-B-A runs): decode
**229.3 tok/s** with the code-tuned MTP head of
[beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP](https://huggingface.co/beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP) (Q8_0, three draft
tokens), against 188.0 tok/s with Qwen's own MTP head and one draft token (+22.0 %, +17.9…+26.1); the agent tool-call score
is unchanged (0.406 against 0.403). The MTP vocabulary and `FLE_SAMPLE_TOPK=1` together gave +7.1 % (+6.5…+7.7), with
outputs identical on 24 of 24 tasks. The quant's KL divergence against Qwen4-35B-A3B in BF16 is 0.0365
(mean over Python documentation, German Wikipedia, German Kubernetes documentation and agent transcripts), against 0.0439
for unsloth's UD-Q4_K_XL at 23.02 GiB.

What we run for Tess, and every variable, is in [docs/fle/ENV.md](ENV.md). The MoE line for DeepSeek V4.1 Flash, Rin and
Qwen3.8-Flash-Next stays [v1.2.6](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v1.2.6).

## Known issues

As in [v1.4.1](RELEASE-v1.4.1.md). For Qwen4-35B-A3B on 32 GB with 163,840 tokens of f16 KV cache, the MTP head and the
vision projector, `-ub 2048` does not fit next to a 22.95 GiB quant: use `-ub 1024`. Leave `FLE_HC_LR` off.

## Requirements

- **CUDA 13.4**, so an NVIDIA driver of release 580 or newer.
- **Windows:** the package needs the upstream cudart (`cudart-llama-bin-win-cuda-13.4-x64.zip` from llama.cpp's
  releases) next to the binaries.

## Links

- [FLE Link](https://flelink.run): one-click FLE, recipe `{{PENDING: recipe}}` ([source](https://github.com/sirfyyn/flelink))
- Tess on Hugging Face: `{{PENDING: model repository}}`

## Checksums (SHA-256)

```
{{PENDING}}  fle-{{PENDING}}-bin-ubuntu-cuda-13.4-x64.tar.gz
{{PENDING}}  fle-{{PENDING}}-bin-win-cuda-13.4-x64.zip
```

The same values are in the attached `SHA256SUMS`.
