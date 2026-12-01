# FLE v1.4.0 (release notes)

> Commit, workflow run and checksums are filled in from the build.

Portable binary packages of the FLE engine, built from source by GitHub Actions from commit `{{PENDING: sha8}}`, the
tagged commit. The workflow is [`fle-binaries.yml`](https://github.com/sirfyyn/FastLocalExperts/blob/v1.4.0/.github/workflows/fle-binaries.yml),
run `{{PENDING}}`.

The easiest way to run this release is [**FLE Link**](https://flelink.run), the desktop app for FLE: it installs the
engine, picks the recipe and sets the flags ([source](https://github.com/sirfyyn/flelink)). The recipe for Kate is
`kate-27b-dspine`.

## What changed since v1.3.1

v1.4.0 moves the dense line from upstream llama.cpp `344846b4f` (2026-10-30) onto the upstream release **v1.1.0**
(`171527522`, 2026-11-26), with all FLE changes of v1.3.1 carried over. It is exactly the source Kate v2 has been served
with since 1 December 2026, apart from source comments and the files that only the public repository carries.

| Change | Switch | Effect |
|---|---|---|
| **Upstream v1.0.0 and v1.1.0**, among them upstream's own Gated DeltaNet replay (#31669), which rolls rejected drafts back by replaying the accepted tokens, and the DFlash variant layout (#32016, #31904) | always on | see below |
| **DSpine on the new DFlash layout**: the DSpine draft model is a variant of upstream's DFlash graph (`src/models/dflash-dspine-fle.cpp`); partial-vocabulary heads work as in v1.3.1 | - | same drafts as v1.3.1 |
| **`FLE_RS_WINDOW` and `FLE_GDN_REPLAY` removed**: upstream's replay does their work | ignored if set | - |
| Prefix checkpoint (`FLE_CKPT_PRAEFIX`, `FLE_CACHE_LOAD_PIN`) moved to upstream's new slot scheduler (`tools/server/server-slot-sched.cpp`) | as in v1.3.1 | as in v1.3.1 |

**Measured on Kate v2** (one RTX PRO 4500 Blackwell 32 GB, agent tasks, temperature 1.0, paired bootstrap over tasks):

| Setup | v1.3.1 source | v1.4.0 source | Difference (95 %) |
|---|---|---|---|
| Our production settings, 7 seeds, 168 paired runs | 165.9 tok/s | 180.0 tok/s | **+8.5 %** (+3.7 to +13.5) |
| FLE Link recipe settings, 2 seeds, 46 paired runs (v1.3.1 = the released binary) | 135.7 tok/s | 151.5 tok/s | **+11.6 %** (+4.9 to +19.6) |

Draft acceptance is unchanged (−0.9 %, −6.0 to +4.3), prefill +0.5 %. KL divergence of Kate's output between the two
sources: 0.00042 (P99 0.0041, same top token 99.23 %), all of it from upstream: FLE v1.4.0 against plain upstream v1.1.0
gives 0 on the same text. `test-backend-ops`: Gated DeltaNet 94/94, `FLASH_ATTN_EXT` 4430/4430, `MUL_MAT` with
`FLE_IQ4_MMA` 509/509.

What we run for Kate v2: `LLAMA_DFLASH_DEV=1 FLE_SAMPLE_TOPK=1 FLE_CKPT_PRAEFIX=1 FLE_CKPT_PRAEFIX_MIN=4096
FLE_CACHE_LOAD_PIN=1`, DSpine b16 head with `--spec-draft-n-max 15` and `--spec-draft-sampling probabilistic`, n-gram
drafts with `--spec-ngram-mod-n-max 15`, f16 KV cache. Every variable is documented in [docs/fle/ENV.md](ENV.md). The MoE
line stays [v1.2.6](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v1.2.6) (DeepSeek V4.1 Flash, Rin,
Qwen3.8-Flash-Next).

## Known issues

- `FLE_IQ4_MMA` is slower in decode, leave it off. A persistent n-gram table makes benchmark runs depend on earlier runs.
- `--cache-ram` stores whole prompt states in host RAM; with long agent prompts one state takes about 1.7 GB per 22k
  tokens. Size it to the free RAM of the machine, not to the maximum.
- `FLE_RS_SEQ=32` with n-gram drafts up to 32 tokens was 2.6 % slower than the default on Kate (−5.7 to +0.1), so it is
  not in our setup.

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
