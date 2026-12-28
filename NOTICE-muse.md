# Muse Glimmer 1.5

- `models/templates/muse-glimmer-1.5.jinja` is the chat template of Meta's Muse Glimmer 1.5
  (https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B, `chat_template.jinja`), released under the Apache License 2.0
  (full text: [licenses/LICENSE-Apache-2.0](licenses/LICENSE-Apache-2.0)).
- `common/parsers/muse.cpp` is adapted from llama.cpp's `common/parsers/muse-glimmer.cpp` and `common/parsers/muse-spark.cpp` (MIT, Copyright (c) 2023-2026 The ggml authors,
  see [LICENSE](LICENSE)) and replaces both.
- `src/unicode-case.h` is generated from the Unicode Character Database 15.1.0, Copyright © 2023 Unicode, Inc., used under the Unicode License V3
  (full text: [licenses/LICENSE-Unicode](licenses/LICENSE-Unicode)).
- The recipes `recipes/muse-glimmer-1.5-30b.toml` and `recipes/muse-glimmer-1.5-30b-nvfp4.toml` download model files that are not part of FLE: Muse Glimmer 1.5 by Meta (Apache License 2.0; Meta also publishes a usage
  policy, `USAGE_POLICY.md` in the model repository), as GGUF files from unsloth
  (https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF, Apache License 2.0). The UD-IQ4_XS file is quantized by unsloth; the NVFP4 file and the DFlash-2
  draft head are Meta's own quantized versions, converted to GGUF by unsloth.
