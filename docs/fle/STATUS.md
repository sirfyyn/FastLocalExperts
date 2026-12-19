# FLE status: `/metrics`, `--status-every`, `fle-status`

Three ways to see how a running `llama-server` is doing. All of them read state that already exists; none of them adds work to the decode loop.

| | what | switch | cost when off |
|---|---|---|---|
| `/metrics` | Prometheus text, more series | `--metrics` (`LLAMA_ARG_ENDPOINT_METRICS`) | nothing |
| status line | one line in the log every N seconds | `--status-every N` (`LLAMA_ARG_STATUS_EVERY`) | nothing (no thread) |
| `fle-status` | full-screen status like `htop`, separate program | none, it only reads over HTTP | nothing (separate process) |

## New `/metrics` series

The existing `llamacpp:` series are unchanged. New series (all prefixed `llamacpp:`):

| series | type | meaning |
|---|---|---|
| `uptime_seconds` | gauge | seconds since the server started |
| `slots_total` | gauge | number of slots |
| `moe_cache_hits_total{model}` | counter | expert lookups served from the device cache |
| `moe_cache_misses_total{model}` | counter | expert lookups not in the cache |
| `moe_cache_misses_cpu_total{model}` | counter | of the misses, computed on the CPU |
| `moe_cache_uploaded_bytes_total{model}` | counter | host to device bytes uploaded for misses |
| `moe_cache_copied_experts_total{model}` | counter | experts copied from the cache for large batches |
| `ctx_checkpoints_created_total` | counter | context checkpoints created |
| `ctx_checkpoints_restored_total` | counter | context checkpoints restored for a prompt |
| `kv_cells_used`, `kv_cells_total` | gauge | tokens held by the slots (prompt cache included) / context size |
| `device_memory_used_bytes{device,type}`, `device_memory_total_bytes{device,type}` | gauge | memory of every GPU and of the host, as the driver reports it (all processes) |
| `process_resident_bytes` | gauge | resident set of `llama-server` (Linux) |
| `log_warnings_total`, `log_errors_total` | counter | warning and error lines logged since the process started |

`model` is `target` or `draft` (the draft model has its own cache when it runs with `--moe-cache-mib`). The MoE series appear only if the context has an expert cache. The acceptance per draft position already exists as `spec_decode_num_accepted_tokens_per_pos_total{position}`; divide it by `spec_decode_num_drafts_total` for the rate per position.

`GET /metrics?keep_buckets=1` reads the metrics without resetting the throughput averages (`prompt_tokens_seconds`, `predicted_tokens_seconds`), which every other scrape resets. `fle-status` uses it, so it does not disturb a Prometheus that scrapes at the same time.

`GET /fle/log` (also needs `--metrics`) returns the last 64 warnings and errors as JSON: `{"warnings": n, "errors": n, "lines": [{"t": unix, "level": "warn"|"error", "msg": ...}]}`.

## `--status-every N`

Logs one line every N seconds (0 = off, the default):

```
status: busy 1/1 | decode 238 t/s | draft 0.68 | moe hit 97 % | kv 41 % | vram 25.1/32 GiB
```

`decode` and `prefill` are tokens per second of decode / prompt time in the window since the last line (`-` if nothing was generated), `draft` is accepted/drafted in the window (since start if there were no drafts), `moe hit` the cache hit rate in the window, `kv` the used share of the context, `vram` the sum over all GPUs. `warn N err M` is appended when new warnings or errors were logged. It does not need `--metrics`.

## `fle-status`

```
fle-status [--url http://host:port] [--api-key KEY] [--once] [--interval S]
```

Built with the other tools (`cmake --build build --target fle-status`, binary `build/bin/fle-status`). It reads `/health`, `/props`, `/slots`, `/metrics` and `/fle/log` once a second. Start the server with `--metrics`; `/slots` is on by default. Plain HTTP only: for a remote server use an ssh tunnel (`ssh -L 8080:127.0.0.1:8080 host`). `FLE_STATUS_URL` and `LLAMA_API_KEY` are read as defaults.

Tabs:

- **Overview** (the start): what the server does now (idle, reading the prompt, writing a reply, queued requests) and the context of the busy slot as one strip (prompt, reply, free). Decode large, with the average, the last run, the best run and a chart of the last seconds. Four tiles: prefill, draft (tokens per step and acceptance per position), prompt cache (share of the last prompt taken from the cache), prompt time (of the last run). Then one tile per GPU, RAM, KV cache and expert cache, and the recent runs as a table. Pink only marks what is running right now. From 100 x 28 cells the tiles have frames; from 60 x 20 a compact version without frames; smaller terminals see a hint to use 5 Details.
- **Slots**: every slot with its prompt, decoded tokens and context; a click shows the slot JSON. Below, the runs (busy periods) with prefill/decode speed, draft acceptance and cache hit rate.
- **Cache**: expert cache of the target and the draft model (hit rate, hits, misses, CPU share, upload volume and rate), acceptance per draft position, KV, checkpoints, devices.
- **Log**: the last warnings and errors.
- **Details**: the overview as a list of rows, each with details on a click: state, model and quant, build, uptime, speeds, draft acceptance, expert cache, KV, VRAM and RAM, checkpoints, the last runs and warnings.

The overview uses 256 colours (`ESC[38;5;Nm`), as the macOS Terminal has no 24-bit colour. `q` closes `fle-status` only; the server keeps running.

Keyboard: `q` quit, `Tab`, `1`-`5`, left/right switch tabs, up/down (or `j`/`k`) select a row, `Enter` or space opens its details, `PgUp`/`PgDn`/`Home`/`End` scroll.

Mouse: click a tab, click a row (a second click closes the details), wheel scrolls. The program turns on the SGR mouse mode (`ESC[?1000h ESC[?1006h`) and turns it off again on exit and on `SIGINT`/`SIGTERM`/`SIGHUP`. While the mouse mode is on, selecting text needs `Shift` in most terminals.

A *run* is a stretch of polls in which tokens were processed or a slot was busy. The server does not report per-request timings in `/metrics`, so the runs are derived from the counter differences between two polls; concurrent requests are merged.

`--once` prints a text version of the list tabs (Details, Slots, Cache, Log) without control characters (for scripts and tickets). It polls twice, one second apart, so the speeds are current. Exit code 0 if the server is ready, 1 if it is unreachable or still loading.

## Cost

- `--metrics` off and `--status-every 0`: no code of this feature runs, except one relaxed atomic increment per warning/error log line, and two integer increments per created or restored context checkpoint.
- A scrape or a status line runs one task in the main loop between two decodes: it copies a few counters, sums the slots' token counts, and asks the backends for the free memory (`cudaMemGetInfo` for each GPU). Nothing is computed per token.
- The MoE cache counters are the ones the cache always kept for its exit log (plain integer additions in the copy callback); `/metrics` only reads them.
