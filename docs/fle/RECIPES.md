# Recipes in the engine release

From v1.5.2 on every FLE release carries its recipes. A recipe is the file FLE Link and
`llama-server --recipe` both read (format: [FLE Link's RECIPES.md](https://github.com/sirfyyn/flelink/blob/main/docs/RECIPES.md),
engine side: [QOL.md](QOL.md)). The point: a new switch, a new default or a new `min_version` arrives with the engine. FLE Link 2.x
comes in the same package and has these recipes compiled in; an older FLE Link does not know a new recipe.

## Where the recipes come from

`recipes/<id>.toml` in this repository, one file per recipe, the file name is the id. This repository is the source from
v1.5.2 on, and FLE Link 2.x (`flelink/` here) compiles these files in. FLE Link 0.1.x keeps recipes of its own for the 1.x engines.

- Seeded on 8 December 2026 by copying the three `dense`-line recipes from FLE Link at commit `753df94` (`tess-35b-a3b`,
  `tess-35b-a3b-24gb`, `kate-27b-dspine`). Katy (`moe` line) and the DeepSeek/Rin recipes stay in FLE Link: this engine does not run them.
- `muse-glimmer-1.5-30b` (from v2.2.0): Meta's Muse Glimmer 1.5 30B as unsloth's UD-IQ4_XS quant with Meta's DFlash-2 draft head, both files from unsloth's
  repository at a fixed revision, text only. Offered on request: FLE Link lists it, but does not suggest it first.
- `muse-glimmer-1.5-30b-nvfp4` (from v2.2.0): Meta's own NVFP4 version of the model (trained for 4 bits, converted to GGUF by unsloth), for long prompts on
  Blackwell cards: it reads prompts 1.65x as fast as the recipe above. Also text only and on request.
- A recipe is written down from the measured production profile of the model: the arguments and variables that the measurement
  ran with, the measured numbers in the comments. Change a recipe in the same commit as the engine change that makes it faster, so the
  release and its settings cannot drift apart.
- `python3 .github/fle-binaries/fle_recipes.py check` validates the folder (Python 3.11 or newer): valid TOML, `id` = file name,
  `[model]`, `[engine] line` and `min_version`, engine variables only (`FLE_*`, `GGML_*`, `LLAMA_*`), every `{extra:key}` has its
  `[[extra]]`. A `PENDING` marker is a warning (finish the number before the release).

## What the release carries

| file | content |
|---|---|
| `fle-<sha8>-bin-ubuntu-cuda-13.4-x64.tar.gz`, `fle-<sha8>-bin-win-cuda-13.4-x64.zip` | the binaries and `recipes/*.toml` plus `recipes/index.txt` (one id per line), so `llama-server --recipe list` and `--recipe ID` work next to the program |
| `fle-<sha8>-recipes.tar.gz` | the folder `recipes/` alone (same files, same `index.txt`), platform independent, reproducible; made by the workflow, not attached to the release |
| `SHA256SUMS` | the checksums of the two packages; the owner signs it as `SHA256SUMS.minisig` |

`fle-binaries.yml` builds the three files as workflow artifacts (job `recipes` for the archive, `package.py --recipes-dir recipes` for
the packages). The smoke test of both packages runs `--recipe list` and `--recipe ID --recipe-print` for every listed id
(`--require-recipes`), so a package whose recipes the engine cannot read does not pass.

## Releasing

1. Run the workflow for the release branch, download the two packages.
2. `sha256sum fle-*-bin-* > SHA256SUMS`, create the release with the two packages and `SHA256SUMS`.
3. Sign it as for every FLE release (FLE Link's `docs/RELEASING.md`): `minisign -S -s ~/.minisign/flelink.key -m SHA256SUMS`, upload
   `SHA256SUMS.minisig`. Without the signature FLE Link does not install the engine.

How they are used: FLE Link 2.x uses the recipes compiled into it. The files in `recipes/` of the package are for `llama-server --recipe`.
