# nvfp4-quant

`nvfp4_quant.py` makes the fast, coarser variant of a mixture-of-experts GGUF: the routed experts become `GGML_TYPE_NVFP4` (4 bits, one 8-bit float
scale per 16 values, 4.5 bits per weight) with one FP32 scale per expert matrix; every other tensor is copied byte for byte from a finished GGUF.
The experts are rounded once, from the BF16 GGUF the finished file was made from. Requantizing the finished file rounds them twice.

It needs torch and nothing else (numpy only for `--stats FILE.npz`). It runs on the CPU unless `--device cuda:0` is given.

```bash
Q="python tools/nvfp4-quant/nvfp4_quant.py"
# 1. the rules side by side on a few experts, error at the matrices' outputs on held-out text
$Q compare --release REL.gguf --bf16 BF16.gguf --stats ACTIVATIONS/ --layers 20 --experts 0-7 --device cuda:0
# 2. write the file (interrupted: the same command again)
$Q build --release REL.gguf --bf16 BF16.gguf --out OUT.gguf --rule gptq --stats ACTIVATIONS/ --device cuda:0
# 3. structure, errors against BF16 and against the finished file, all other tensors byte for byte
$Q verify --out OUT.gguf --bf16 BF16.gguf --release REL.gguf
```

| `--rule` | needs | what it does |
|---|---|---|
| `amax` | nothing | ggml's own rule: scale = largest value / 6 per 16 values, no matrix scale (for comparison) |
| `lsq` | nothing | matrix scale plus the 8-bit scale of least squared error per 16 values |
| `wlsq` | `--imatrix` or `--stats` | the same, each column weighed by the mean square of that expert's input |
| `gptq` | `--stats` | error feedback through the second moment of each expert's input, then `--sweeps` passes of coordinate descent on the same error |

- **Statistics.** `--stats DIR` reads the inputs of the experts as recorded by `fle-kl-aktiv` (`LNN.gu.*` for gate and up, `LNN.d.*` for down: rows in
  F16, the chosen experts as I32, a `.meta` file with one line `ne0 ne1 n_used n_tokens` per recorded call). `--stats FILE.npz` reads Basalt's expert
  statistics. `--damp` and `--prior` keep the rounding from fitting the recorded text too closely.
- **Mixed layers.** `--keep-layers 36-39` leaves those layers in the finished file's finer types. The kernels take a type per layer: gate, up and down
  of a layer are NVFP4 or none of them is.
- **The source check.** `build` first compares a few experts of the finished file with the BF16 file. It stops when they are further apart than
  quantization explains, or when much of the difference lies in one direction: that is an edit of the weights (an ablation, a merged LoRA) between
  the two files, and the BF16 file from after that edit is the right one.
- **The MTP block** keeps the finished file's tensors. With a draft model of its own the loader skips that block, and a `.scale` tensor nobody asks for
  ends in "wrong number of tensors".
- **ggml fallback.** FLE's own graph computes the file too; it takes 4-bit activations on Blackwell cards unless `GGML_CUDA_MMQ_PREC=q8` is set.

`test_nvfp4_quant.py` runs in under a minute on a CPU (needs numpy and gguf-py).

The rounding rules follow Basalt's converter (MIT, see `third_party/basalt/NOTICE`).
