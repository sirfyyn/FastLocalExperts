# Recipes in the engine release

From v1.5.2 on every FLE release carries its recipes. A recipe is the file FLE Link and
`llama-server --recipe` both read (format: [FLE Link's RECIPES.md](https://github.com/sirfyyn/flelink/blob/main/docs/RECIPES.md),
engine side: [QOL.md](QOL.md)). The point: a new switch, a new default or a new `min_version` arrives with the engine, and FLE Link
needs no release of its own for it.

## Where the recipes come from

`recipes/<id>.toml` in this repository, one file per recipe, the file name is the id. This repository is the source from
v1.5.2 on; FLE Link's built-in recipes (`crates/flelink-core/recipes/`) stay as the fallback for releases before v1.5.2 and for the
`moe` line, so the two copies do not need to be kept in step for those.

- Seeded on 8 December 2026 by copying the three `dense`-line recipes from FLE Link at commit `753df94` (`tess-35b-a3b`,
  `tess-35b-a3b-24gb`, `kate-27b-dspine`). Katy (`moe` line) and the DeepSeek/Rin recipes stay in FLE Link: this engine does not run them.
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
| `fle-<sha8>-recipes.tar.gz` | the folder `recipes/` alone (same files, same `index.txt`), platform independent, reproducible; FLE Link downloads this one without the engine |
| `SHA256SUMS` | the checksums of all three (and of whatever else the release has); the owner signs it as `SHA256SUMS.minisig` |

`fle-binaries.yml` builds the three files as workflow artifacts (job `recipes` for the archive, `package.py --recipes-dir recipes` for
the packages). The smoke test of both packages runs `--recipe list` and `--recipe ID --recipe-print` for every listed id
(`--require-recipes`), so a package whose recipes the engine cannot read does not pass.

## Releasing

1. Run the workflow for the release tag, download the three artifacts.
2. `sha256sum fle-*-bin-* fle-*-recipes.tar.gz > SHA256SUMS`, create the release with the files and `SHA256SUMS`.
3. Sign it as for every FLE release (FLE Link's `docs/RELEASING.md`): `minisign -S -s ~/.minisign/flelink.key -m SHA256SUMS`, upload
   `SHA256SUMS.minisig`. Without the signature FLE Link neither installs the engine nor uses its recipes.

How FLE Link uses them: it takes `fle-*-recipes.tar.gz` from the release of the engine that is installed, checks the signature of
`SHA256SUMS` and the SHA-256 of the archive, and keeps the files in `<data>/engine-recipes/<tag>/`; see FLE Link's `docs/RECIPES.md`.
