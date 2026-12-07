# FLE v1.5.1 (release notes)

> Commit, workflow run and checksums are filled in from the build.

Portable binary packages of the FLE engine, built from source by GitHub Actions from commit `{{PENDING: sha8}}`, the
tagged commit. The workflow is [`fle-binaries.yml`](https://github.com/sirfyyn/FastLocalExperts/blob/v1.5.1/.github/workflows/fle-binaries.yml),
run `{{PENDING}}`.

The easiest way to run this release is [**FLE Link**](https://flelink.run), the desktop app for FLE: it installs the
engine, picks the recipe and sets the flags ([source](https://github.com/sirfyyn/flelink)).

## What changed since v1.5.0

v1.5.1 is v1.5.0 with fewer variables to set. Four switches that were measured faster with identical outputs are now **on
by default**, so `llama-server` runs Kate and Tess at full speed without them:

| Switch | Before | Now | What it does |
|---|---|---|---|
| `FLE_RS_VIEW` | off | **on** | Gated DeltaNet layers read their state through a view instead of a copy (one sequence, one state cell). Kate +1.0 %, identical outputs (v1.4.1). |
| `FLE_SAMPLE_TOPK` | off | **on** | The sampler only builds the top-k candidates when nothing before top-k needs the whole vocabulary; falls back by itself for penalties, grammar and logit bias. Katy +2.6 %, Tess +2.1 %, identical outputs. |
| `FLE_CKPT_PRAEFIX` | off | **on** | A pinned context checkpoint at the end of the system and tool messages, so a long chat that changes late does not recompute the whole prompt. Kate: first turn after compaction 40.8 → 28.8 s, same answers. Shortest prefix now 4096 tokens (was 256). |
| `FLE_CACHE_LOAD_PIN` | off | **on** | Loads a prompt from the RAM cache despite a small overlap if it carries such a pinned checkpoint. Needed for the saving above when another client came in between. |

- `FLE_<NAME>=0` turns one of them off; `FLE_<NAME>=1` still works, so recipes written for v1.5.0 run unchanged.
- `FLE_DEFAULTS=0` turns all four off and gives the v1.5.0 behaviour without variables (for A/B baselines).
- At start the server logs one line with what it runs with:
  `FLE defaults: FLE_RS_VIEW=1 FLE_SAMPLE_TOPK=1 FLE_CKPT_PRAEFIX=1 (min 4096 tokens) FLE_CACHE_LOAD_PIN=1`.

Each switch is read once at start, so the defaults cost nothing per token. Nothing else changed: same source as v1.5.0
(`3d77e779d`) plus these defaults.

**Measured** (one RTX PRO 4500 Blackwell 32 GB and one RTX PRO 2000 16 GB, agent tasks, temperature 1.0, A-B-B-A, v1.5.0
with the full recipe against v1.5.1 without the four variables): {{PENDING: Messung Kate 32 GB, Tess 32 GB, Tess 16 GB}}.

Every variable is documented in [docs/fle/ENV.md](ENV.md). The MoE line stays
[v1.2.6](https://github.com/sirfyyn/FastLocalExperts/releases/tag/v1.2.6).
