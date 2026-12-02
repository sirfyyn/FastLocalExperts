# FLE v1.4.1 (release notes)

> Commit, workflow run and checksums are filled in from the build.

Portable binary packages of the FLE engine, built from source by GitHub Actions from commit `{{PENDING: sha8}}`, the
tagged commit. The workflow is [`fle-binaries.yml`](https://github.com/sirfyyn/FastLocalExperts/blob/v1.4.1/.github/workflows/fle-binaries.yml),
run `{{PENDING}}`.

The easiest way to run this release is [**FLE Link**](https://flelink.run), the desktop app for FLE: it installs the
engine, picks the recipe and sets the flags ([source](https://github.com/sirfyyn/flelink)). The recipe for Kate is
`kate-27b-dspine`.

## What changed since v1.4.0

v1.4.1 is v1.4.0 with one engine change. It is exactly the source Kate v2 has been served with since 2 December 2026,
apart from source comments and the files that only the public repository carries.

| Change | Switch | Effect |
|---|---|---|
| **State view for a single cell**: with one sequence and one recurrent-state cell (`--parallel 1`), the Gated DeltaNet layers read their convolution state (replay) and their recurrent state through a view instead of gathering row 0 into a copy, two kernels less per layer and forward pass. The gathers of the pending inputs stay, their sources are written in the same round. | `FLE_RS_VIEW=1` (off by default; does nothing without the conditions) | see below |

**Measured on Kate v2** (one RTX PRO 4500 Blackwell 32 GB, our production settings, agent tasks, temperature 1.0, the same
build with and without the switch, two seeds in opposite order, paired bootstrap over tasks): decode 185.1 → 187.0 tok/s,
**+1.0 %** (+0.9 to +1.1), 48 paired runs. Draft acceptance and tokens per run are unchanged, and the outputs are identical on
24 of 24 tasks in both seeds.

What we run for Kate v2: `LLAMA_DFLASH_DEV=1 FLE_SAMPLE_TOPK=1 FLE_RS_VIEW=1 FLE_CKPT_PRAEFIX=1 FLE_CKPT_PRAEFIX_MIN=4096
FLE_CACHE_LOAD_PIN=1`, DSpine b16 head with `--spec-draft-n-max 15` and `--spec-draft-sampling probabilistic`, n-gram
drafts with `--spec-ngram-mod-n-max 15`, f16 KV cache. Every variable is documented in [docs/fle/ENV.md](ENV.md). The MoE
line stays [v1.2.6](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v1.2.6).

## Known issues

As in [v1.4.0](RELEASE-v1.4.0.md): leave `FLE_IQ4_MMA` off, measure with a cold or frozen n-gram table, size `--cache-ram`
to the free RAM of the machine, and `FLE_RS_SEQ=32` is slower on Kate.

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
