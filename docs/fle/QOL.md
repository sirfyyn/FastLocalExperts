# FLE everyday helpers (QoL)

Six small things that make `llama-server` easier to start, read and stop. None of them touches the decode loop: they run at
start-up, in a signal handler, or once per request (one relaxed atomic store). All are off or invisible unless you use them,
except the start report and the Ctrl+C behaviour, which replace plain log lines.

The status screen (`--status-every`, `/metrics` series, `fle-status`) is a separate part: see `docs/fle/STATUS.md`.

## 1. `--recipe NAME`

A recipe is one TOML file with the model files and the server arguments that were measured for them. The format is the one FLE Link
reads (`docs/RECIPES.md` in the flelink repo); the engine understands the part that matters for starting and ignores the rest
(title, note, chat, requires, sha256, size).

```
llama-server --recipe tess-35b-a3b --recipe-models ~/models
llama-server --recipe ./my.recipe.toml -c 32768        # flags after the recipe win
llama-server --recipe list                              # recipes found in the search path
llama-server --recipe tess-35b-a3b --recipe-print       # print the command line and exit
```

| option | meaning |
|---|---|
| `--recipe NAME\|FILE` | a path (contains `/` or ends in `.toml`) or an id looked up as `<dir>/<id>.toml` |
| `--recipe-dir DIR` | recipe folder, repeatable; also `$FLE_RECIPE_DIR`; then `recipes/` next to the binary, `../share/fle/recipes`, `./recipes` |
| `--recipe-models DIR` | where the model files are; also `$FLE_MODELS_DIR`; a file is looked for as `DIR/file`, `DIR/<repo>/file`, then next to the recipe |
| `--recipe-vram GiB` | pick the `[[run.variant]]` for this much GPU memory instead of the detected one |
| `--recipe-print` | print the expanded command line and the environment, do not start |

What is read: `[model] files` (the first file is `-m`), `[draft]`, `[mmproj]`, `[[extra]]` (`{draft}`, `{mmproj}`, `{extra:key}` in
arguments and environment), `[run] context` (`-c`), `args`, `env` (inline or `[run.env]`), `[[run.variant]]` (the largest `vram_gib` that
the largest GPU reaches; its context replaces `[run].context`, its args are appended, its env is merged, `drop_env` removes names),
`[engine] min_version / max_version` (shown by `--recipe-print`). Placeholders `{physical_cores}`, `{physical_cores_up_to_8}`,
`{profile}`, `{hot_mlock_gb}` are filled in.

Rules:
- The recipe's arguments go **in front of** yours. The last value of a flag wins, so `-c`, `-ub` or `--port` on the command line override the recipe.
- A flag you give replaces the same flag of the recipe (the common aliases such as `-c` / `--ctx-size` count as one), so the parser does not warn
  about a flag given twice; the same goes for a flag that the recipe repeats in a variant. `--recipe-print` shows the command line after this.
- A variable from the recipe's `env` is set only if it is not set already (your shell wins); `FLE_RECIPE_ACTIVE=<id>` is set for the start report.
  The recipe's env is set while the arguments are parsed, after the libraries were loaded: the switches they read at load time are read
  again right after the `recipe …` line (`FLE_BASALT`: Basalt is loaded there, its `fle-basalt: loaded …` line follows the `recipe` line;
  `FLE_SAMPLE_ZEIT`, `FLE_RUNDEN_ZEIT`). So `--recipe` acts like the same variables set in the shell. Without `--recipe` nothing is read again.
- Missing files are listed with the places that were searched; nothing is downloaded. `--recipe-print` works without the files.
- `unset_env` (a list FLE Link uses to cancel its own automatic values) has no meaning in the engine and is ignored: the engine sets no such values.
- A recipe never runs code. Parse errors name the line.

### How it fits with FLE Link

The recipe file is the same one. FLE Link downloads the files, picks the engine line, sets its own automatic arguments and then starts
`llama-server`. With the engine carrying the recipes there are two ways, and they can coexist:

1. FLE Link keeps expanding the recipe itself (today) and starts the server with plain arguments. Nothing changes for it.
2. FLE Link reads `recipes/` from the release of the installed engine and starts `llama-server --recipe ID --recipe-models <its models folder>`.
   Then a new switch or a new default arrives with the engine, and FLE Link needs no release for it. The variant choice, the placeholders and
   the "your flags win" rule are the same on both sides, so a recipe behaves the same when started by hand.

The release carries `recipes/*.toml` and `recipes/index.txt` (one id per line, written by `package.py`) next to the program, so that
`--recipe list` can list them, and as `fle-<sha8>-recipes.tar.gz`; all of it is in `SHA256SUMS` ([RECIPES.md](RECIPES.md)). FLE Link-only fields (the `[model] size` fit check before a download, `[requires]`) stay in FLE Link.
The `min_version` check is not enforced by the engine (it does not know its release tag at run time; `llama_build_info()` is the commit).

## 2. Start report

When the model and context are ready, one block replaces the flood of loader lines (`FLE_COMPACT_LOG=1` forces the compaction, `=0` turns it off;
it is on when stderr is a terminal, and `-lv` above info turns it off):

```
fle: ---- start report ---------------------------------------------------------
fle: model    Tess-Qwen4-35B-A3B  (qwen4exp ..., 23.0 GiB, 34.7 B parameters)  [recipe tess-35b-a3b]
fle: context  65536 tokens (model trained for 262144), 1 slot, batch 1024 / ub 1024, KV f16/f16, flash-attn on
fle: layers   41/41 layers to GPU
fle: memory   CUDA0 (RTX PRO 4500 ...): weights 23566 + KV/states 1612 + compute 701 = 25879 MiB of 32110 MiB, 5400 MiB free
fle: draft    MTP, up to 3 tokens
fle: switches FLE_MTP_VOCAB=... FLE_SAMPLE_TOPK=1
fle: warning  12 x model has unused tensor (xx MiB in total, ignored)
fle: loaded in 18.4 s
```

Identical warnings (digits ignored) are written once and counted in the block; known warnings get a line with the fix
(`-> raise the memory-lock limit ...`). The warning counters of `/metrics` still count every line. With a terminal on stdout and stderr a
progress bar with the time left is drawn while the model loads (`FLE_PROGRESS=0` turns it off). Loader lines that were left out are printed if an error follows.

## 3. Crash report

On `GGML_ABORT`/`GGML_ASSERT`, an uncaught exception, SIGSEGV, SIGBUS, SIGFPE, SIGILL or SIGABRT the server writes `fle-crash-<time>.txt`:
version and build, command line (the value after `--api-key` is replaced by `***`), the `FLE_*`, `GGML_*`, `LLAMA_*` environment, the prompt
length of the request that was started last and a backtrace. The terminal gets one line with the path. The folder is `$FLE_CRASH_DIR`, else
the working directory, else `$TMPDIR` or `/tmp`. `FLE_CRASH_REPORT=0` turns it off. ggml no longer starts gdb at an abort
(it dumped gdb output into the log); `GGML_BACKTRACE_GDB=1` brings it back. The exit status and core dump are those of the signal.
The handler uses a separate stack, so a stack overflow is caught too. Not on Windows (no report file there).

## 4. `--fit-report`

```
llama-server -m model.gguf --fit-report -c 65536 -ub 1024 -ctk q8_0 -ctv q8_0
```

Estimates from the GGUF header alone (no weights read, no backend, no GPU) the memory a start with these settings needs, compares it with the free
VRAM (`nvidia-smi`, or `FLE_FIT_VRAM_MIB`), prints "FITS" or "DOES NOT FIT" with the headroom, the largest context for each `-ub` (4096 to 128)
and a suggestion. Exit status 0 fits, 2 does not fit, 1 error; the last line is `fit-report: ...` for scripts. The numbers are calibrated on Tess
(qwen4exp, 32 GB RTX PRO 4500, 64k: 24 686 estimated against 24 684 MiB measured); other architectures are estimates, MLA and
multi-GPU splits are not modelled. Not a replacement for `-fit on`, which measures with the real allocator; it answers "what would fit" before loading.

## 5. Ctrl+C and `--port auto`

- The first Ctrl+C (or SIGTERM) prints "interrupted, shutting down cleanly; press Ctrl+C again to stop at once" and stops the server the clean way;
  the second one ends the process immediately (`_exit(130)`), also when a shutdown hangs. During the model load the first Ctrl+C cancels the load at
  the next tensor and exits with status 130. While resolving or downloading a model (nothing to unwind) Ctrl+C ends the process at once as before.
- `--port auto` (or `LLAMA_ARG_PORT=auto`) lets the system pick a free port; the log line `listening on http://127.0.0.1:PORT` names it.
  It is `--port 0` with a name, and it has the limits of port 0 (not with several TCP addresses).

## 6. Load progress

See the start report: a bar `fle: loading model [#######.....] 54%  12 s left` on a terminal, one line per stage (model, draft head, vision projector).
The time left is extrapolated from the elapsed time of the stage; it is shown after 3 % and one second.

## 7. Working with it: one line per request, errors that say what helps

Measured on 16 Dec 2026 by starting the server, sending requests and making the usual mistakes:

| situation | before | now |
|---|---|---|
| every request | eight slot lines (slot chosen by LCP similarity, graphs reused, graph reallocs, …) | one line: `fle: slot 0  read 20 tok (+38 cached) 493 t/s  wrote 7 tok 57.7 t/s  0.1 s  context 65 of 1024 (6 %)`, with `draft 2.31/step` when a draft runs and `-> the context is almost full: raise -c` from 90 % |
| `--ctx-sise 4096` | `error: invalid argument: --ctx-sise` | `…; did you mean --ctx-size?` (edit distance at most 2, or a quarter of the name) |
| `--no-mmap`, `--mmap`, `--mlock` | `error: invalid argument` | `… is gone in this version; use --load-mode none` (`mmap`, `mmap+mlock`) |
| `-m` names no file | four loader lines with timestamps | `error: no model file at PATH` and a hint, before anything loads |
| prompt longer than the slot | `… try increasing it` | `… try increasing it: start the server with -c 4096` (the request plus a quarter, in steps of 1024; with slots that share `-c`, times the slots and `-np 1`; beyond the trained context: send less) |
| `FLE_SAMPLE_TOPKK=1` | ignored without a word | start report: `warning  FLE_SAMPLE_TOPKK is not a switch of this engine; did you mean FLE_SAMPLE_TOPK? (it has no effect)` |
| `llama-server --help` | 805 lines | on a terminal 75: the options most starts need, each with its full text, and where the rest is (`--help-all`; a pipe or file still gets every option) |
| no API key | the warning without a reason | the hint says why it matters also on 127.0.0.1: any web page open in the browser can send requests |
| `fle-status` | the model as its full path; "Last runs: none yet" after finished requests | the file's name; "none since fle-status started (it sees a run while it watches; the totals are under Speed)" |

How: the log filter of the start report (`common_log_set_filter`) may now rewrite a line in place, so the request line keeps
its place among the others. After the report it stays installed only on a terminal (`FLE_COMPACT_LOG`), and
`FLE_REQUEST_LOG=0` keeps the slot's own lines. Warnings, errors and every line it does not know pass unchanged; a log file
(`--log-file`, stderr not a terminal) gets the old lines. The known `FLE_*` names come from the sources and `docs/fle/ENV.md`
at configure time (`cmake/fle-env-known.cmake`, 184 names on RC2), so the list cannot go stale against a build; only a name
one or two letters away from a known one is reported, so FLE Link's own variables (`FLE_HOME`, `FLE_BENCH_URL`, …) stay
silent. Cost: the filter runs per log line, not per token (the decode loop logs nothing at the info level).
Measured 16 Dec 2026, A-B-C-C-B-A on the RTX PRO 2000 (Llama 3.2 1B, 6 x 256 tokens per start, temperature 0): RC2
281.0 t/s, this branch 280.3 with the request lines and 280.6 with `FLE_COMPACT_LOG=0`; the filter itself -0.10 %, the
branch -0.24 % against RC2, both inside the drift of one series (RC2 alone 281.7 -> 280.3). Not yet paired with `fle_ab`
on Tess.

## 8. `flelink status` (FLE Link side)

Built in sirfyyn/flelink#148: `flelink status [URL] [--once] [--json]` starts this engine's `fle-status` when it is beside `llama-server`, else FLE Link's own Running screen. The original plan: `flelink status [--url URL] [--once]` shows the same screen as `fle-status` (it reads `/metrics`, `/slots`, `/props`, `/fle/log`);
`flelink completions bash|zsh|fish|powershell` prints the shell completion (clap_complete). Entry points are `crates/flelink-cli` (the subcommand) and the
TUI in `flelink-tui` (the screen can reuse the layout; the mouse is already there with crossterm). One hour, in an own draft PR after the clean-up PRs A/B.

## Tests

`tests/test-fle-recipe.cpp` (ctest label `behavior`): the TOML reader, variants, placeholders, "your flags win", `--port auto`.
Probes without GPU (CPU server, 2B model): recipe print/list/errors, `--port auto`, clean stop with one SIGINT, load cancelled by SIGINT
(exit 130), crash report after SIGSEGV with the api key hidden, the load bar and start report on a pseudo-terminal, `--fit-report`.

## Cost and risk

Nothing runs per token. Per request: one relaxed atomic store (crash report). Per log line: one atomic load (filter pointer); the filter is only set between
the start of the model load and the start report. Per load callback (at most 5 a second): the progress bar. The signal handlers are installed before the model load
(they were after it); a Ctrl+C in the window between is handled instead of killing the process.
