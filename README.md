<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/fle/banner-marble-dark.jpg">
    <source media="(prefers-color-scheme: light)" srcset="media/fle/banner-marble-light.jpg">
    <img alt="FLE 2.0 Marble: the engine and its app, in one package." src="media/fle/banner-marble-light.jpg" width="860">
  </picture>
</p>

<div align="center">

# FLE 2.0 · Marble

**FLE is a llama.cpp fork that runs large language models fast on one GPU. Version 2 ships the engine, FLE Link,
the measured recipes and a status monitor as one package.**

*Best performance measured on Linux.*

[Open Weights](https://flelink.run/models/) · [Results](#measured-on-one-machine) · [Releases](https://github.com/sirfyyn/FastLocalExperts/releases) ·
[flelink.run](https://flelink.run) · [Technical report (1.x)](https://sirfyyn.github.io/FastLocalExperts/) · [YouTube](https://www.youtube.com/@sir_fyyn)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23272400.svg)](https://doi.org/10.5281/zenodo.23272400)
[![Release](https://img.shields.io/github/v/release/sirfyyn/FastLocalExperts)](https://github.com/sirfyyn/FastLocalExperts/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Open Weights](https://img.shields.io/badge/open%20weights-flelink.run-yellow)](https://flelink.run/models/)

</div>

On Linux and Windows with an NVIDIA card, `curl -fsSL https://flelink.run/install.sh | sh` (Windows:
`irm https://flelink.run/install.ps1 | iex`) puts FLE 2.1.0 in place. Or download the package for your system from the
[release](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v2.1.0), unpack it and run one line. FLE Link downloads the files for your card, checks that they fit and starts the engine next to it
with the measured switches:

```bash
tar -xzf fle-b0d7a50f-bin-ubuntu-cuda-13.4-x64.tar.gz
cd fle-b0d7a50f-bin-ubuntu-cuda-13.4-x64
./flelink run tess-35b-a3b                 # Tess v2 on a 32 GB card
./flelink run tess-35b-a3b-24gb            # 24 GB
./flelink run tess-35b-a3b-16gb            # 16 GB, a small part of the experts in RAM
./flelink run tess-35b-a3b-16gb-quality    # 16 GB with experts in RAM, closer to the original
```

On Windows unpack `fle-b0d7a50f-bin-win-cuda-13.4-x64.zip` and use `.\flelink.exe run …`. There is no Mac package. If you
already have the files, the engine reads the same recipe without FLE Link:

```bash
llama-server --recipe list                                         # recipes in the package
llama-server --recipe tess-35b-a3b-16gb --recipe-models <folder>   # start from a recipe
llama-server --recipe tess-35b-a3b-16gb --recipe-print             # show the command line, start nothing
```

Already on FLE Link 0.1.x? It keeps running Tess v1 and tells you that FLE 2 is available. The install line puts FLE 2 in
place and keeps 0.1.x beside it as `flelink-0.1`.

The engine serves an OpenAI- and Anthropic-compatible API. What you use is up to you: the terminal, the browser interface
of FLE Link or only the API. FLE Link 2.0 has no desktop app; the desktop app stays with FLE Link 0.1.x.

## What is new in 2.1

- **Prompt reading runs through Basalt** on the 32 GB and 24 GB recipes, with FLE's own weights: 10,177 instead of 5,604
  tok/s on a 32 GB card.
- **A new draft head for Tess (MTP v3)**, and drafts and answers share their random draws, so more drafts are accepted.
- **24 GB cards with a monitor** keep the fast path: a part of eight layers' experts moves to system memory by itself.
- **FLE Link reports nothing on its own.** The two anonymous counts are gone.

Numbers, limits and a known issue (Tess sometimes repeats itself while thinking) are in the
[release notes](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v2.1.0).

## What is new in 2.0

- **One package.** Engine, FLE Link 2.0 (terminal interface and browser interface), the recipes and the monitor share one
  version. FLE Link finds the engine next to it in the unpacked folder; there is nothing else to install.
- **Basalt decode path.** For Tess (Qwen4-35B-A3B) on a Blackwell GPU under Linux, decode and the MTP draft run on the
  kernels of [Basalt](https://github.com/jesdga95/basalt), built as a separate library (`libfle-basalt.so`). The engine
  leaves it off unless `FLE_BASALT=1` is set; the Tess v2 recipes turn it on under Linux. The Windows package is built
  without Basalt.
- **A monitor.** `fle-status` shows in the terminal what the engine does: speed, draft acceptance, cache and memory
  (Linux package).
- **Recipes come with the engine.** Each package carries the recipes measured for it in `recipes/`: `./flelink run
  tess-35b-a3b` downloads the files and starts, `llama-server --recipe tess-35b-a3b --recipe-models <folder>` starts from
  files you already have, `llama-server --recipe list` names them all.
- **Easier to start and stop.** One start report replaces the flood of loader lines, loading shows the time left, a crash
  writes a report file, `--fit-report` says what fits before anything loads, the first Ctrl+C stops cleanly and the
  second at once, and `--port auto` picks a free port.
- **Measured defaults.** `FLE_RS_VIEW`, `FLE_SAMPLE_TOPK`, `FLE_CKPT_PRAEFIX` and `FLE_CACHE_LOAD_PIN` were faster with
  identical outputs and are now on by default; `FLE_DEFAULTS=0` turns them off.
- **FLE Link 2.0.** One command per recipe: `flelink run <recipe>` checks that the model fits the card and the RAM before
  anything downloads, fetches the files from Hugging Face and starts the engine of the same package. It also offers a
  chat and the API. FLE Link 0.1.x stays for Tess v1 and the 1.x engines.

All changes, switches and known limits are in the
[release notes](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v2.0.0).

## Measured on one machine

I build FLE for my own workstation and measure every step on it: AMD Ryzen 9 9950X3D (16 cores), 120 GB DDR5, one NVIDIA
RTX PRO 4500 Blackwell (32 GB), Linux. The 16 GB rows come from an RTX PRO 2000 in the same machine.

| Model | Card | FLE 1.x | FLE 2.1 |
|---|---|---|---|
| Tess (Qwen4-35B-A3B), v1 on 1.x, [v2 SpedUp](https://huggingface.co/sirfyyn/Tess-Qwen4-35B-A3B-GGUF-SpedUp) on 2.x | 32 GB | 239.5 tok/s (v1.5.0) | **360 tok/s** |
| Tess | 24 GB, limit simulated on the 32 GB card | 244.0 tok/s (v1.5.0) | **357 tok/s**; 342 with 1 GB taken for a desktop |
| Tess | 16 GB | 76.1 tok/s, experts in RAM (v1.5.0) | **131 tok/s**; 76 with the quality recipe |
| [Kate](https://huggingface.co/sirfyyn/Kate-Qwen-27B-GGUF-SpedUp-Abliterated) (27B, dense) | 32 GB | 177.1 tok/s (v1.5) | 177.7 tok/s, same switches |
| [Rin](https://huggingface.co/sirfyyn/Rin-Deepseek-V4.1-Flash-1017-FLE-GGUF) (DeepSeek V4.1 Flash, 763B) | 32 GB and RAM | **53.4 tok/s** (v1.2.6 package check) | stays on the 1.2 line |
| DeepSeek V4.1 Flash, ISTA-DASLab IQ2_XXS with DSpark | 32 GB and RAM | **50.6 tok/s** (v1.2.5), 37.6 without the draft | stays on the 1.2 line |

Tess: agent tasks with 8k to 33k token prompts at temperature 1.0, three runs, FLE 2.1.0, 23 Dec 2026. On the same cards and
tasks llama.cpp with unsloth's quant of the same card class decoded 191 tok/s on 32 GB, 202 on 24 GB and 63.7 on 16 GB
(18 to 23 Dec, not in the same run), so FLE 2.1 with Tess v2 is 1.9, 1.8 and 2.1 times as fast
([release notes](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v2.1.0)). The Kate row is from 2.0; 2.1.0 gives the same answers at the same speed.
Rin, DeepSeek V4.1 Flash, Katy and Qwen3.8-Flash-Next keep running on the 1.2 line through FLE Link 0.1.x; installing FLE
2.0 does not touch them. Rin is lossy: KL divergence 0.29 against the original, ISTA's IQ2_XXS 0.25
([v1.2.6](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v1.2.6)). DeepSeek: three fresh starts at 49.8, 50.8
and 50.6 tok/s; the draft does not change the output at temperature 0.

**Quality.** Tess v2 SpedUp's 32 GB quant has a mean KL divergence of 0.0129 against the Tess v2 weights in BF16 it was
quantized from; unsloth's UD-Q4_K_XL of the same size on the card has 0.0440 against Qwen4-35B-A3B in BF16. Both are
measured on the same four kinds of text ([model card](https://huggingface.co/sirfyyn/Tess-Qwen4-35B-A3B-GGUF-SpedUp)).

**What is still slow.** Prompt reading on 16 GB cards: 1,256 tok/s on the RTX PRO 2000, unchanged since 2.0.4. On 32 GB, FLE
2.1.0 writes Tess 25 % faster than Basalt 0.10.0 with Tess converted to its format, on the same 24 agent tasks (358 against 288
tok/s), and reads prompts 17 % slower (8,757 against 10,502). With its own Qwen4 package Basalt 0.7.1 was faster at writing, 397
tok/s on the same card, in a lossier format (KL divergence 0.0718 by its own figure, Tess 0.0129). On Windows and on cards before Blackwell, FLE computes without Basalt.

**Still true from 1.x.** On Qwen3.8-Flash-Next, the moe line decoded 2.49 times as fast as upstream llama.cpp
(`a8c9a4e7c`, same file, same GPU, 16 threads, [report 5.1](https://sirfyyn.github.io/FastLocalExperts/#s5-1)) and 23 %
faster than [Strata](https://github.com/Niko1221/strata), 91.2 against 74.0 tok/s on six tasks, medians of separate runs
([5.3](https://sirfyyn.github.io/FastLocalExperts/#s5-3)). Prefill was slower: upstream with `-ub 4096` read 4k and 8.6k
prompts 24 % and 12 % faster, Strata 2.3 to 2.7 times as fast. FLE-IQ3_M stays within the KL-divergence noise of Unsloth
UD-IQ4_XS at 4.8 GB less ([report 3](https://sirfyyn.github.io/FastLocalExperts/#s3)).

## Open Weights

Our models and draft heads, each measured against the original, all listed on [flelink.run/models](https://flelink.run/models/).

| Model | What it is | Engine |
|---|---|---|
| [Tess v2 SpedUp](https://huggingface.co/sirfyyn/Tess-Qwen4-35B-A3B-GGUF-SpedUp) | Qwen4-35B-A3B trained for agents, for 32, 24 and 16 GB cards, with our MTP v3 draft head | v2.0.0, v3 head from v2.1.0 |
| [Tess v2 SpedUp Abliterated](https://huggingface.co/sirfyyn/Tess-Qwen4-35B-A3B-GGUF-SpedUp-Abliterated) | the same, abliterated; recipes end in `-abliterated` | v2.0.0 |
| [Tess v1](https://huggingface.co/sirfyyn/Tess-Qwen4-35B-A3B-FLE-GGUF) | Qwen4-35B-A3B for 32, 24 and 16 GB cards, abliterated, with our MTP v2 draft head | v1.5.0 or newer |
| [Kate](https://huggingface.co/sirfyyn/Kate-Qwen-27B-GGUF-SpedUp-Abliterated) | dense 27B, abliterated, IQ4_XS 15.48 GB with a DSpine draft head of 1.26 GB | dense line, 2.0 |
| [Katy](https://huggingface.co/sirfyyn/Katy-27B-GGUF) | dense 27B, IQ4_XS 15.3 GB, with a DFlash2 draft head ([details](https://sirfyyn.de/en/katy/)) | v1.2.6 or newer, 1.2 line |
| [Rin](https://huggingface.co/sirfyyn/Rin-Deepseek-V4.1-Flash-1017-FLE-GGUF) | DeepSeek V4.1 Flash (763B), 2-bit from ISTA-DASLab's GSQ-RCO quants (MIT), a hot half on the GPU and a cold half in RAM; with the [DSpark draft model](https://huggingface.co/sirfyyn/DeepSeek-V4.1-Flash-1017-DSpark-FLE-GGUF) | v1.2.6 or newer, 1.2 line |
| [Qwen3.8-Flash-Next FLE](https://huggingface.co/sirfyyn/Qwen3.8-Flash-Next-FLE-GGUF) | FLE-IQ3_M 88.87 GB, FLE-IQ3_XXS 79.48 GB, FLE-IQ2_M 71.62 GB and the MTP head (1.53 GB); the pruned [REAP448](https://huggingface.co/sirfyyn/Qwen3.8-Flash-Next-FLE-REAP448-GGUF) at 82.00 GB | 1.2 line |

## How it works

With none of its switches set, FLE behaves like the llama.cpp it is based on; the switches are in
[docs/fle/ENV.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.1.0/docs/fle/ENV.md) and, for those new in 2.0,
in the [release notes](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v2.0.0). Four parts carry the speed.

- **Draft heads.** A small head proposes the next tokens and the main model checks them in one pass, so it still decides
  every token. Tess drafts up to five tokens with MTP v3, the code-tuned MTP head of
  [beanscrack](https://huggingface.co/beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP) trained further on Tess's own answers. Kate
  drafts with a DSpine head, Rin with DSpark, Qwen3.8-Flash-Next with its own MTP head.
- **Expert cache.** A mixture-of-experts model uses only a few experts per token. When they do not fit on the card, FLE
  keeps the hot ones in a GPU cache and computes the rest on the CPU: Tess on 16 GB with the quality recipe, Rin and
  Qwen3.8-Flash-Next.
- **Basalt decode kernels.** Basalt is an engine with kernels written for each model shape, Blackwell only. FLE 2 builds
  its kernels for Qwen4-35B-A3B as `libfle-basalt.so` and loads them at run time. FLE keeps the server, the sampler, the
  weights and the KV cache; Basalt computes the decode step and the check of the drafts, and on 24 and 32 GB the prompt. With images, more than one request
  at a time or another GPU, FLE's own graph computes, with the same outputs as FLE without Basalt.
- **Recipes.** One TOML file holds the model files and the start arguments measured for them. They come in `recipes/` of
  the package; FLE Link and `llama-server --recipe` read the same file, pick the same variant for the system, and a flag
  you give wins over the recipe ([QOL.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.0.0/docs/fle/QOL.md),
  [RECIPES.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.0.0/docs/fle/RECIPES.md)).

```mermaid
flowchart LR
    R(["request"]) --> H["draft head<br/>proposes the next tokens"]
    H --> C{"Tess on a Blackwell GPU,<br/>Linux, one request?"}
    C -- "yes" --> B["Basalt decode kernels<br/>libfle-basalt.so"]
    C -- "no" --> G["FLE's ggml graph<br/>with the expert cache"]
    B --> K["main model checks the drafts in one pass<br/>and keeps the tokens it agrees with"]
    G --> K
    K --> H
```

## The monitor shows what the engine does

`fle-status` reads a running server over HTTP, like `htop` for the engine. FLE Link starts the server with `--metrics`,
so `./fle-status` works right after `./flelink run`; a server you start yourself needs `--metrics`. The first tab is an
overview: idle, reading a prompt or writing, the decode speed large with a chart of the last seconds, draft acceptance
per position, how much of the last prompt came from the prompt cache, one tile per GPU, RAM, KV cache and expert cache,
and the recent runs. Further tabs show the slots, the caches, the log and every value as a list. Keyboard and mouse both
work, and `--once` prints text for scripts. `llama-server --status-every N` writes one status line to the log every N
seconds instead. Neither adds work to the decode loop
([STATUS.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.0.0/docs/fle/STATUS.md)). `fle-status` is in the Linux
package; the Windows package does not carry it yet.

## Build it yourself

FLE builds like llama.cpp ([docs/build.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.0.0/docs/build.md)):

```bash
git clone --branch v2.0.0 https://github.com/sirfyyn/FastLocalExperts
cd FastLocalExperts
# CUDA architecture: 89 for Ada, 120 for Blackwell
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --config Release -j
```

For the Basalt decode path add `-DFLE_BASALT_DECODE=ON` (Linux, CUDA 13 or newer, Blackwell) and start with `FLE_BASALT=1`.
`build/bin/` then holds `llama-server` and `fle-status`. `llama-server --recipe tess-35b-a3b --recipe-models <folder>`
starts from a recipe in `recipes/`, `--recipe-print` shows the command line it expands to. The release packages need
CUDA 13.4, so an NVIDIA driver of release 580 or newer.

FLE Link lives in the folder `flelink/`, a Rust workspace of its own; the CMake build does not touch it:

```bash
cd flelink
cargo build --locked --release -p flelink
```

Put `target/release/flelink` next to `llama-server` (or set `FLE_ENGINE`), and `flelink run <recipe>` starts that engine.

## The 1.x line stays

1.x had two engine lines without shared code. The moe line runs very large MoE models with their experts in RAM (Rin,
DeepSeek V4.1 Flash, Qwen3.8-Flash-Next) and Katy with its DFlash2 head; its last release is
[v1.2.6](https://github.com/sirfyyn/FastLocalExperts/tree/v1.2.6). The dense line (v1.3.0 to v1.5.x) runs Kate and
Tess and continues as 2.0; its release notes are in [docs/fle/](https://github.com/sirfyyn/FastLocalExperts/tree/v2.0.0/docs/fle).
The README of the 1.x line is kept at
[a6ed339f1](https://github.com/sirfyyn/FastLocalExperts/tree/a6ed339f1747ddb7caca2588e4c23160221cfa0e). The
[technical report](https://sirfyyn.github.io/FastLocalExperts/) ([PDF](https://sirfyyn.github.io/FastLocalExperts/fle-paper.pdf))
describes the 1.x moe line on Qwen3.8-Flash-Next and stays as it is. FLE Link 2.0 is part of this repository; FLE Link
0.1.x and the website flelink.run stay in [sirfyyn/flelink](https://github.com/sirfyyn/flelink).

## Built on llama.cpp and other projects

FLE is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). The 2.0 tree is based on llama.cpp v1.1.0, with
later upstream changes such as Qwen4 (#33380, #33626) taken by cherry-pick. What FLE does not change works as in upstream;
its README is kept in [README-llama.cpp.md](README-llama.cpp.md).

| Project | What FLE adopted | Line | Notice |
|---|---|---|---|
| [Basalt](https://github.com/jesdga95/basalt) (Jesús Gulfo, MIT), a fork of Strata | The decode kernels for Qwen4-35B-A3B, 119 files adapted, built as `libfle-basalt.so`. | 2.0 | [NOTICE-basalt.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.0.0/NOTICE-basalt.md) |
| [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0) | One marked section of attention code inside Basalt's kernels. | 2.0 | [NOTICE-basalt.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.0.0/NOTICE-basalt.md) |
| [Infernix](https://github.com/wallawalla47/infernix) (Apache-2.0) | Two optional CUDA paths written for FLE after reading its design; no code copied. | dense, 2.0 | [NOTICE-infernix.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.0.0/NOTICE-infernix.md) |
| DSpine draft model support (patch by AjHomelab, MIT) | The DSpine model type behind Kate's draft head. | dense, 2.0 | [NOTICE-dspine.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.0.0/NOTICE-dspine.md) |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (Iwan Kawrakow, MIT) | The trellis types `IQ2_KT`/`IQ3_KT`/`IQ4_KT` in the 1.2 line; a kernel for short matrix-vector rows in 2.0. | 1.2, 2.0 | [NOTICE-ik_llama.md](NOTICE-ik_llama.md) |
| [FreeToken](https://github.com/FlashML-org/FreeToken) (Apache-2.0, arXiv:2608.16157) | The hybrid pager path and the bandwidth rule for staging experts. | 1.2 | [NOTICE-freetoken.md](NOTICE-freetoken.md) |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) (Apache-2.0) | The idea of running MoE experts on the CPU while attention stays on the GPU. No code. | 1.2 | - |
| [Strata](https://github.com/Niko1221/strata) (MIT) | Ideas and code from the serving stack, such as the expert pager and the early slot save; in 2.0 also through Basalt. | 1.2, 2.0 | [NOTICE-strata.md](NOTICE-strata.md) |

NOTICE-basalt.md also names the llama.cpp and ExLlamaV3 parts inside Basalt's code and the Apache-licensed parts left out.

## Project status

This is a private project: I build it for my own machine and publish it as it is. Hints, findings and bug reports are
always welcome; acting on them can take a while, and there is no support promise. Issues and pull requests are the best
way to send them.

## Citation

The technical report describes the 1.x moe line. If you use FLE or the FLE model files, please cite it. It is archived on
Zenodo, [doi:10.5281/zenodo.23272400](https://doi.org/10.5281/zenodo.23272400); GitHub's "Cite this repository" uses
[CITATION.cff](CITATION.cff).

```bibtex
@misc{bitzer2026fle,
  author       = {Max Bitzer},
  title        = {{FLE}: Fast Local Experts. An 89 GB Mixture-of-Experts model at ~90 tokens/s on one 32 GB GPU},
  year         = {2026},
  month        = oct,
  doi          = {10.5281/zenodo.23272400},
  note         = {Technical report, version 1.0.2. Engine: https://github.com/sirfyyn/FastLocalExperts
                  (tag v1.0.1, same engine code as v1.0).
                  Model files: https://huggingface.co/sirfyyn/Qwen3.8-Flash-Next-FLE-GGUF and
                  https://huggingface.co/sirfyyn/Qwen3.8-Flash-Next-FLE-REAP448-GGUF},
  howpublished = {\url{https://sirfyyn.github.io/FastLocalExperts/}}
}
```

## License

FLE is released under the MIT License ([LICENSE](LICENSE)), like llama.cpp; FLE Link is MIT as well. Third-party notices
are in the `NOTICE-*.md` files, the license texts of Basalt and of the Apache-2.0 parts in
[licenses/](https://github.com/sirfyyn/FastLocalExperts/tree/v2.0.0/licenses). The Qwen3.8-Flash-Next model files fall
under the Qwen Community License 1.0; for the other models, see their model cards.

Made by Max Bitzer ([sirfyyn](https://github.com/sirfyyn)). Engine patches, measurements and documentation were made
together with Claude (Anthropic, Claude Code).
