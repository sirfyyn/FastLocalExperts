<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sirfyyn/FastLocalExperts/main/media/fle/banner-marble-dark.jpg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/sirfyyn/FastLocalExperts/main/media/fle/banner-marble-light.jpg">
    <img alt="FLE 2.0 Marble: the engine and its app, in one package." src="https://raw.githubusercontent.com/sirfyyn/FastLocalExperts/main/media/fle/banner-marble-light.jpg" width="860">
  </picture>
</p>

<div align="center">

# FLE 2.2 · Marble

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
`irm https://flelink.run/install.ps1 | iex`) puts FLE 2.2.0 in place. Or download the package for your system from the
[release](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v2.2.0), unpack it and run one line. FLE Link downloads the files for your card, checks that they fit and starts the engine next to it
with the measured switches:

```bash
tar -xzf fle-*-bin-ubuntu-cuda-13.4-x64.tar.gz
cd fle-*-bin-ubuntu-cuda-13.4-x64
./flelink run tess-35b-a3b                 # Tess v2 on a 32 GB card, accurate
./flelink run tess-35b-a3b-32gb-fast       # Tess v2 on a 32 GB card, fast and coarser (Linux, Blackwell)
./flelink run tess-35b-a3b-24gb            # 24 GB
./flelink run tess-35b-a3b-16gb            # 16 GB, a small part of the experts in RAM
./flelink run tess-35b-a3b-16gb-quality    # 16 GB with experts in RAM, closer to the original
```

On Windows unpack `fle-…-bin-win-cuda-13.4-x64.zip` and use `.\flelink.exe run …`. There is no Mac package. If you
already have the files, the engine reads the same recipe without FLE Link. After the install line write `flelink` without the `./`:

```bash
./llama-server --recipe list                                         # recipes in the package
./llama-server --recipe tess-35b-a3b-16gb --recipe-models <folder>   # start from a recipe
./llama-server --recipe tess-35b-a3b-16gb --recipe-print             # show the command line, start nothing
```

Run these in the unpacked folder (after the install line on Linux: `~/.local/share/fle/current`), and start `./flelink run <recipe>` there once before: it puts the
CUDA 13 runtime next to the engine. The package does not contain it, and without it the engine computes on the CPU. `<folder>` is a folder with all files of the
recipe, or FLE Link's own `models` folder: `~/.local/share/fle/models` on a new installation, and `flelink system` prints the data folder.

Already on FLE Link 0.1.x? It keeps running Tess v1 and tells you that FLE 2 is available. The install line puts FLE 2 in
place and keeps 0.1.x beside it as `flelink-0.1`.

The engine serves an OpenAI- and Anthropic-compatible API. What you use is up to you: the terminal, the browser interface
of FLE Link or only the API. FLE Link 2.0 has no desktop app; the desktop app stays with FLE Link 0.1.x.

## What is new in 2.2

- **A second Tess file for 32 GB cards, fast and coarser.** `tess-35b-a3b-32gb-fast` writes 507 tok/s with thinking on and reads prompts at
  20,606 tok/s on an RTX PRO 4500 with its n-gram table in RAM. The accurate file stays the default.
- **16 GB cards read prompts through Basalt too:** 3,406 → 8,635 tok/s with the default recipe, 2,666 →
  6,024 tok/s with the quality recipe (RTX PRO 4500 limited to 16 GB, 1 GB of it taken for a desktop). On a real RTX PRO 2000 it is
  1,305 → 2,472 and 761 → 1,118 tok/s.
- **Muse Glimmer 1.5 30B**, Meta's dense model for programming and agents, runs with two recipes, text only ([below](#muse-glimmer-15-30b)).
- **Linux with an RTX 40 or RTX 30 card:** in 2.1.0 the Tess recipes end the server while it starts. This is fixed in the code. We have no such
  card and have not tried it on one.

Numbers, limits and what the speed costs are in the
[release notes](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v2.2.0).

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

| Model | Card | FLE 1.x | FLE 2.x |
|---|---|---|---|
| Tess v2, fast and coarser file | 32 GB | - | **591 tok/s** (v2.2.0) |
| Tess (Qwen4-35B-A3B), v1 on 1.x, [v2 SpedUp](https://huggingface.co/sirfyyn/Tess-Qwen4-35B-A3B-GGUF-SpedUp) on 2.x, accurate file | 32 GB | 239.5 tok/s (v1.5.0) | **388 tok/s** (v2.2.0), 360 (v2.1.0) |
| Tess | 24 GB, limit simulated on the 32 GB card | 244.0 tok/s (v1.5.0) | **407 tok/s**; 372 with 1 GB taken for a desktop (v2.2.0); 357 and 342 (v2.1.0) |
| Tess | 16 GB | 76.1 tok/s, experts in RAM (v1.5.0) | **141 tok/s**; 83 with the quality recipe (v2.2.0); 131 and 76 (v2.1.0) |
| [Kate](https://huggingface.co/sirfyyn/Kate-Qwen-27B-GGUF-SpedUp-Abliterated) (27B, dense) | 32 GB | 177.1 tok/s (v1.5) | 177.7 tok/s, same switches |
| [Muse Glimmer 1.5](#muse-glimmer-15-30b) (30B, dense, text only) | 32 GB | - | **126 tok/s**, thinking high (v2.2.0) |
| [Rin](https://huggingface.co/sirfyyn/Rin-Deepseek-V4.1-Flash-1017-FLE-GGUF) (DeepSeek V4.1 Flash, 763B) | 32 GB and RAM | **53.4 tok/s** (v1.2.6 package check) | stays on the 1.2 line |
| DeepSeek V4.1 Flash, ISTA-DASLab IQ2_XXS with DSpark | 32 GB and RAM | **50.6 tok/s** (v1.2.5), 37.6 without the draft | stays on the 1.2 line |

Tess on 2.x: agent tasks with 8k to 33k token prompts at temperature 1.0, answers of up to 600 tokens with thinking off, three runs; v2.1.0 on 23 Dec, v2.2.0 on
26 and 27 Dec 2026. The fast file had its n-gram table in RAM. With thinking on and answers of up to 300 tokens the fast file writes 508 tok/s and the accurate one
340. The comparison with llama.cpp under the same conditions (198 tok/s) is in the
[release notes](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v2.2.0). The Kate row is from 2.0; 2.1.0 gives the same answers at the same speed.
Rin, DeepSeek V4.1 Flash, Katy and Qwen3.8-Flash-Next keep running on the 1.2 line through FLE Link 0.1.x; installing FLE
2.0 does not touch them. Rin is lossy: KL divergence 0.29 against the original, ISTA's IQ2_XXS 0.25
([v1.2.6](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v1.2.6)). DeepSeek: three fresh starts at 49.8, 50.8
and 50.6 tok/s; the draft does not change the output at temperature 0.

**Quality.** Tess v2 SpedUp's 32 GB quant has a mean KL divergence of 0.0129 against the Tess v2 weights in BF16 it was
quantized from; unsloth's UD-Q4_K_XL of the same size on the card has 0.0440 against Qwen4-35B-A3B in BF16. Both are
measured on the same four kinds of text ([model card](https://huggingface.co/sirfyyn/Tess-Qwen4-35B-A3B-GGUF-SpedUp)).
The fast file is measured in another way, on the answers of 417 conversations from Basalt's public quality suite: 0.047 when reading
and 0.037 when writing. The accurate 32 GB file has 0.0225 there and Basalt's NVFP4 pack of Qwen4 0.071. Numbers from the two
ways cannot be compared with each other.

**Against Basalt.** On 28 Dec 2026, on the same card and the same 24 agent tasks (answers of up to 300 tokens, thinking on, temperature 1, two runs of three seeds),
the fast file wrote 508 tok/s and read prompts at 20,326 tok/s. Basalt 0.11.0 with its own Qwen4 pack and its faster head wrote 397 and read 18,144. Our accurate
file, at 340 and 11,780, is slower than Basalt's pack. These are different models with different draft heads, so this compares whole packages, not engines alone; most of the lead comes
from the draft head. Settings, temperature 0 and a rented RTX 5090, where the lead is smaller, are in the
[release notes](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v2.2.0). Many of FLE's kernels for Tess come from Basalt (see
[below](#built-on-llamacpp-and-other-projects)).

**What is still slow.** Tess with more than one request at a time, on Windows and on cards before Blackwell: there FLE computes without Basalt. Kate and Muse never
use Basalt.

**Still true from 1.x.** On Qwen3.8-Flash-Next, the moe line decoded 2.49 times as fast as upstream llama.cpp
(`a8c9a4e7c`, same file, same GPU, 16 threads, [report 5.1](https://sirfyyn.github.io/FastLocalExperts/#s5-1)) and 23 %
faster than [Strata](https://github.com/Niko1221/strata), 91.2 against 74.0 tok/s on six tasks, medians of separate runs
([5.3](https://sirfyyn.github.io/FastLocalExperts/#s5-3)). Prefill was slower: upstream with `-ub 4096` read 4k and 8.6k
prompts 24 % and 12 % faster, Strata 2.3 to 2.7 times as fast. FLE-IQ3_M stays within the KL-divergence noise of Unsloth
UD-IQ4_XS at 4.8 GB less ([report 3](https://sirfyyn.github.io/FastLocalExperts/#s3)).

## Muse Glimmer 1.5 (30B)

**[Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** is Meta's dense 30B model for programming and agents. FLE 2.2 runs it from
[unsloth's GGUF files](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) with Meta's DFlash-2 draft head in NVFP4. There are two recipes:
`muse-glimmer-1.5-30b` with unsloth's UD-IQ4_XS quant for everyday use, and `muse-glimmer-1.5-30b-nvfp4` for long prompts on Blackwell cards, with Meta's own
NVFP4 version (trained for 4 bits, converted by unsloth). We publish no model files of our own for it.

| One RTX PRO 4500 (32 GB), Linux, thinking `high` | UD-IQ4_XS | NVFP4 |
|---|---|---|
| Prompt reading on 24 agent tasks | 1,927 tok/s | **3,180 tok/s** |
| Decode on the same tasks (temperature 1.0, answers of up to 600 tokens, 2 runs) | 126 tok/s | 123 tok/s |
| 100 LiveCodeBench tasks solved (temperature 0) | 81 | 81 |
| Tokens per LiveCodeBench task | 10,262 | 9,892 |
| Decode on the LiveCodeBench tasks | 149 tok/s | 140 tok/s |

The LiveCodeBench numbers for UD-IQ4_XS were measured on a development build (FLE 2.1 with the Muse patch), those for NVFP4 on the FLE 2.2 pre-release build. Each
file solved 6 tasks that the other did not. The two agent runs gave 119 and 137 tok/s with UD-IQ4_XS and 125 and 121
with NVFP4, so the difference in decode is within the scatter.

The 100 tasks are drawn at random from LiveCodeBench v6 (January to April 2025) and scored in our own sandbox, so do not compare the numbers with published
scores. Kate, our own 27B model, solved 62 of the same tasks with the same limit of 36,864 tokens per answer, thinking included. The gap comes mostly from the length of its
reasoning: Kate ran out of tokens on 31 tasks and Muse (UD-IQ4_XS) on 7; on the 69 tasks both finished, each solved 62. With its thinking capped at
8,000 tokens Kate solved 73. Both Kate runs are from November 2026 on older engines, and newer engines change its output slightly, so read the gaps as
approximate.

Kate stays ahead elsewhere. In a small tool-choice test of our own, whose expected answers come from Kate's predecessor and so suit Kate, Kate got 23 of 40 right at
temperature 1 (26 at temperature 0, both on older engines) and Muse with thinking on high 14 with UD-IQ4_XS and 15 with Meta's NVFP4 weights in our own
conversion (both on a development build). On the same 24 agent tasks on 26 December 2026, Kate with thinking off decoded 185 tok/s (our own production settings on an older engine, not the recipe) and Muse at its lowest thinking
level 151. With thinking on, on the LiveCodeBench tasks, Muse was the faster one: 149 against 107 tok/s, Kate on the older engine.

**Run it with FLE Link:** `flelink run muse-glimmer-1.5-30b` or `flelink run muse-glimmer-1.5-30b-nvfp4`. FLE Link downloads the files and checks them. By hand, with the
[`hf` CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), in the unpacked folder and after one `./flelink run` of any recipe, which brings the CUDA runtime:

```bash
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --revision 3fd47b689ebdc2e160b537717cae869a85e1811a --local-dir ~/models/muse
./llama-server --recipe muse-glimmer-1.5-30b --recipe-models ~/models/muse
```

For the NVFP4 recipe, download `Muse-Glimmer-1.5-30B-NVFP4.gguf` instead of the UD-IQ4_XS file and use its recipe name.

The recipes ask for 20 GB of system RAM and 17.6 GB of disk (NVFP4: 18.2 GB). From 24 GB of GPU memory all layers run on the card, with 64k tokens of context (128k on 32 GB; we simulated 24 GB on the 32 GB card). Thinking is set to
`high`; Meta's own default, `xhigh`, thinks longer. For shorter thinking send `"reasoning_effort": "low"` with the request, or add `--reasoning-effort low`
when you start `llama-server` by hand. The recipes are text only: FLE 2.2 does not support images with Muse Glimmer 1.5, also not with a
vision file you load yourself. We measured on one Blackwell card on Linux; other cards and Windows are not tested.

## Open Weights

Our models and draft heads, each measured against the original, all listed on [flelink.run/models](https://flelink.run/models/).

| Model | What it is | Engine |
|---|---|---|
| [Tess v2 SpedUp](https://huggingface.co/sirfyyn/Tess-Qwen4-35B-A3B-GGUF-SpedUp) | Qwen4-35B-A3B trained for agents, for 32, 24 and 16 GB cards, with our MTP v3 draft head; for 32 GB also a fast, coarser file with its own MTP v4 head | v2.0.0, v3 head from v2.1.0, fast file from v2.2.0 |
| [Tess v2 SpedUp Abliterated](https://huggingface.co/sirfyyn/Tess-Qwen4-35B-A3B-GGUF-SpedUp-Abliterated) | the same, abliterated; recipes end in `-abliterated` | v2.0.0 |
| [Tess v1](https://huggingface.co/sirfyyn/Tess-Qwen4-35B-A3B-FLE-GGUF) | Qwen4-35B-A3B for 32, 24 and 16 GB cards, abliterated, with our MTP v2 draft head | v1.5.0 or newer |
| [Kate](https://huggingface.co/sirfyyn/Kate-Qwen-27B-GGUF-SpedUp-Abliterated) | dense 27B, abliterated, IQ4_XS 15.48 GB with a DSpine draft head of 1.26 GB | dense line, 2.0 |
| [Katy](https://huggingface.co/sirfyyn/Katy-27B-GGUF) | dense 27B, IQ4_XS 15.3 GB, with a DFlash2 draft head ([details](https://sirfyyn.de/en/katy/)) | v1.2.6 or newer, 1.2 line |
| [Rin](https://huggingface.co/sirfyyn/Rin-Deepseek-V4.1-Flash-1017-FLE-GGUF) | DeepSeek V4.1 Flash (763B), 2-bit from ISTA-DASLab's GSQ-RCO quants (MIT), a hot half on the GPU and a cold half in RAM; with the [DSpark draft model](https://huggingface.co/sirfyyn/DeepSeek-V4.1-Flash-1017-DSpark-FLE-GGUF) | v1.2.6 or newer, 1.2 line |
| [Qwen3.8-Flash-Next FLE](https://huggingface.co/sirfyyn/Qwen3.8-Flash-Next-FLE-GGUF) | FLE-IQ3_M 88.87 GB, FLE-IQ3_XXS 79.48 GB, FLE-IQ2_M 71.62 GB and the MTP head (1.53 GB); the pruned [REAP448](https://huggingface.co/sirfyyn/Qwen3.8-Flash-Next-FLE-REAP448-GGUF) at 82.00 GB | 1.2 line |

## How it works

With none of its switches set, FLE behaves like the llama.cpp it is based on; the switches are in
[docs/fle/ENV.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.2.0/docs/fle/ENV.md) and, for those new in 2.0,
in the [release notes](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v2.0.0). Four parts carry the speed.

- **Draft heads.** A small head proposes the next tokens and the main model checks them in one pass, so it still decides
  every token. Tess drafts up to five tokens with MTP v3, the code-tuned MTP head of
  [beanscrack](https://huggingface.co/beanscrack/Qwen4-35B-A3B-NVFP4-CodeMTP) trained further on Tess's own answers. The fast file
  drafts up to seven with MTP v4, trained from Qwen's own MTP head of 7 December on the same answers. Kate
  drafts with a DSpine head, Muse Glimmer 1.5 with Meta's DFlash-2 head, Rin with DSpark, Qwen3.8-Flash-Next with its own MTP head.
- **Expert cache.** A mixture-of-experts model uses only a few experts per token. When they do not fit on the card, FLE
  keeps the hot ones in a GPU cache and computes the rest on the CPU: Tess on 16 GB with the quality recipe, Rin and
  Qwen3.8-Flash-Next.
- **Basalt decode kernels.** Basalt is an engine with kernels written for each model shape, Blackwell only. FLE 2 builds
  its kernels for Qwen4-35B-A3B as `libfle-basalt.so` and loads them at run time. FLE keeps the server, the sampler, the
  weights and the KV cache; Basalt computes the decode step, the check of the drafts and, since 2.2 on every Tess recipe, the prompt. With images, more than one request
  at a time or another GPU, FLE's own graph computes, with the same outputs as FLE without Basalt.
- **Recipes.** One TOML file holds the model files and the start arguments measured for them. They come in `recipes/` of
  the package; FLE Link and `llama-server --recipe` read the same file, pick the same variant for the system, and a flag
  you give wins over the recipe ([QOL.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.2.0/docs/fle/QOL.md),
  [RECIPES.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.2.0/docs/fle/RECIPES.md)).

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
git clone --branch v2.2.0 https://github.com/sirfyyn/FastLocalExperts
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
| [Basalt](https://github.com/jesdga95/basalt) (Jesús Gulfo, MIT), a fork of Strata | The decode and prompt kernels for Qwen4-35B-A3B, 219 files adapted from versions up to 0.11 and from pull requests, built as `libfle-basalt.so`; the rounding rules of `tools/nvfp4-quant`. | 2.x | [NOTICE-basalt.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.2.0/NOTICE-basalt.md) |
| [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0) | Through Basalt: attention, top-k, FP8 and int8 products, hyper-connections and the NVFP4 expert kernels, in marked sections. | 2.x | [NOTICE-basalt.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.2.0/NOTICE-basalt.md) |
| [ingine-batch](https://github.com/satellitedown/ingine-batch) (satellitedown, Apache-2.0) | Through Basalt: the design of the decode tiles for NVFP4 experts. | 2.2 | [NOTICE-basalt.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.2.0/NOTICE-basalt.md) |
| [Infernix](https://github.com/wallawalla47/infernix) (Apache-2.0) | Two optional CUDA paths written for FLE after reading its design. Through Basalt also adapted code: the recurrence of the prompt path and the NVFP4 prompt experts. | dense, 2.x | [NOTICE-infernix.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.2.0/NOTICE-infernix.md), [NOTICE-basalt.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.2.0/NOTICE-basalt.md) |
| DSpine draft model support (patch by AjHomelab, MIT) | The DSpine model type behind Kate's draft head. | dense, 2.0 | [NOTICE-dspine.md](https://github.com/sirfyyn/FastLocalExperts/blob/v2.0.0/NOTICE-dspine.md) |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) (Iwan Kawrakow, MIT) | The trellis types `IQ2_KT`/`IQ3_KT`/`IQ4_KT` in the 1.2 line; a kernel for short matrix-vector rows in 2.0. | 1.2, 2.0 | [NOTICE-ik_llama.md](https://github.com/sirfyyn/FastLocalExperts/blob/main/NOTICE-ik_llama.md) |
| [FreeToken](https://github.com/FlashML-org/FreeToken) (Apache-2.0, arXiv:2608.16157) | The hybrid pager path and the bandwidth rule for staging experts. | 1.2 | [NOTICE-freetoken.md](https://github.com/sirfyyn/FastLocalExperts/blob/main/NOTICE-freetoken.md) |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) (Apache-2.0) | The idea of running MoE experts on the CPU while attention stays on the GPU. No code. | 1.2 | - |
| [Strata](https://github.com/Niko1221/strata) (MIT) | Ideas and code from the serving stack, such as the expert pager and the early slot save; in 2.0 also through Basalt. | 1.2, 2.0 | [NOTICE-strata.md](https://github.com/sirfyyn/FastLocalExperts/blob/main/NOTICE-strata.md) |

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
[licenses/](https://github.com/sirfyyn/FastLocalExperts/tree/v2.2.0/licenses). The Qwen3.8-Flash-Next model files fall
under the Qwen Community License 1.0; for the other models, see their model cards.

Made by Max Bitzer ([sirfyyn](https://github.com/sirfyyn)). Engine patches, measurements and documentation were made
together with Claude (Anthropic, Claude Code).
