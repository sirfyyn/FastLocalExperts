# FLE v1.3.1 (release notes)

> Commit, workflow run and checksums are filled in from the build.

Portable binary packages of the FLE engine, built from source by GitHub Actions from commit `{{PENDING: sha8}}`, the
tagged commit. The workflow is [`fle-binaries.yml`](https://github.com/sirfyyn/FastLocalExperts/blob/v1.3.1/.github/workflows/fle-binaries.yml),
run `{{PENDING}}`.

The easiest way to run this release is [**FLE Link**](https://flelink.run), the desktop app for FLE: it installs the
engine, picks the recipe and sets the flags ([source](https://github.com/sirfyyn/flelink)). The recipe for Kate is
`kate-27b-dspine`; from FLE Link 0.1.17 it downloads **Kate v2** and uses the switches below.

## What changed since v1.3.0

v1.3.1 is the dense line (upstream llama.cpp `344846b4f` plus FLE) with four changes. It is exactly the source of the build
Kate v2 has been served with since 26 November 2026, apart from translated source comments.

| Change | Switch | Effect (Kate v2, one RTX PRO 4500 Blackwell 32 GB) |
|---|---|---|
| **Prefix checkpoint**: one context checkpoint at the end of the system prompt (tool list included) is pinned and never evicted from the checkpoint ring; the RAM prompt cache may load a stored prompt again if it carries such a checkpoint | `FLE_CKPT_PRAEFIX=1`, `FLE_CKPT_PRAEFIX_MIN=4096`, `FLE_CACHE_LOAD_PIN=1` (all off by default) | An agent that compacts its history no longer recomputes the whole prompt in the first turn after a compaction. Test server: 51,448 → 33,494 tokens recomputed, prefill 40.8 → 28.8 s; answers identical with and without the switches |
| **Rotated K/V order in the flash-attention kernel**, upstream PR #32407 by Gaurav Garg (cherry-picked) | always on | agent +3.7 %, code ±0 (temperature 0, cold n-gram table); outputs identical; `test-backend-ops -o FLASH_ATTN_EXT` 4040/4040 |
| **Partial-vocabulary DSpine heads**: the lattice step takes its rows from the target model's full output matrix when the head has a `d2t` map | - | head cut to 65,536 output tokens: agent +1.5 %, code +2.7 % |
| `FLE_MMVQ_MAX=<n>`: mmvq only up to n tokens per batch | off | tuning aid, not in the production setup |

What we run for Kate v2: `FLE_RS_WINDOW=1 FLE_GDN_REPLAY=1 LLAMA_DFLASH_DEV=1 FLE_SAMPLE_TOPK=1 FLE_CKPT_PRAEFIX=1
FLE_CKPT_PRAEFIX_MIN=4096 FLE_CACHE_LOAD_PIN=1`, DSpine b16 head with `--spec-draft-n-max 15`, n-gram drafts with
`--spec-ngram-mod-n-max 15` instead of 32, f16 KV cache, `--cache-ram 65536`. Paired A-B-B-A against the v1.3.0 setup
(temperature 1.0, production n-gram table frozen): agent 137.2 → 159.3 tok/s (**+16.1 %**), code 138.5 → 147.8 tok/s
(**+6.7 %**), both confirmed. Separately, with a cold table at temperature 0: n-gram length 15 instead of 32 agent +9.6 %,
#32407 agent +3.7 % and code ±0.

Every variable is documented in [docs/fle/ENV.md](docs/fle/ENV.md). The MoE line stays
[v1.2.6](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v1.2.6) (DeepSeek V4.1 Flash, Rin, Qwen3.8-Flash-Next).

## Known issues

As in v1.3.0: `FLE_IQ4_MMA` is slower in decode, leave it off; `FLE_RS_WINDOW` and `FLE_GDN_REPLAY` need `--parallel 1`;
a persistent n-gram table makes benchmark runs depend on earlier runs. The pinned prefix checkpoint lives in host RAM (one
per slot) and is created at the first full prefill after the start.

## Requirements

- **CUDA 13.4**, so an NVIDIA driver of release 580 or newer.
- **Windows:** the package needs the upstream cudart (`cudart-llama-bin-win-cuda-13.4-x64.zip` from llama.cpp's
  releases) next to the binaries.

## Links

- [FLE Link](https://flelink.run): one-click FLE, recipe `kate-27b-dspine` ([source](https://github.com/sirfyyn/flelink))
- [Kate on Hugging Face](https://huggingface.co/sirfyyn/Kate-Qwen-27B-GGUF-SpedUp-Abliterated)

## Checksums (SHA-256)

```
{{PENDING}}  fle-{{PENDING}}-bin-ubuntu-cuda-13.4-x64.tar.gz
{{PENDING}}  fle-{{PENDING}}-bin-win-cuda-13.4-x64.zip
```

The same values are in the attached `SHA256SUMS`.
