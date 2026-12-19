#!/usr/bin/env python3
"""Smoke test for an extracted FLE binary package. Needs no GPU and no NVIDIA driver.

With GGML_BACKEND_DL the CUDA backend is a separate module (libggml-cuda.so /
ggml-cuda.dll). Without a driver it cannot be loaded, the loader skips it and the best
CPU variant computes. This script checks exactly that on the package as it is shipped:

  1. llama-server --version (and the commit it was built from)
  2. llama-server --help lists the FLE options (so it is the FLE build, not plain llama.cpp)
  3. llama-server --list-devices: a CPU backend variant is loaded from the package directory
  4. llama-server on a tiny GGUF (CPU only): wait for /health, one /completion request
     with 16 tokens, check the answer, stop the server
  5. optional (--cuda-stub-dir, Linux): with a stub libcuda.so.1 the CUDA module must load,
     i.e. every symbol of it resolves (libggml-base, cudart, cublas, driver API)
  6. optional (--expect-basalt, Linux): libfle-basalt.so (Basalt's decode kernels, FLE_BASALT=1) is in the
     package; with --cuda-stub-dir it is also dlopen()ed and must report its API version

Only the Python standard library is used.
"""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# stories15M (llama2.c, 15M parameters), q4_0, 19 MB. ggml-org moved the repo; the old URL redirects.
MODEL_URLS = (
    "https://huggingface.co/ggml-org/models-moved/resolve/main/tinyllamas/stories15M-q4_0.gguf",
    "https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories15M-q4_0.gguf",
)
MODEL_SHA256 = "66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739"

# options that only exist in the FLE fork
# v1.3.0 (dense line) adds no command-line options: the FLE build is recognised by its FLE_* switches in the libraries
FLE_OPTIONS = ()
FLE_MARKERS = (b"FLE_RS_SEQ", b"FLE_SAMPLE_TOPK")  # v1.4.0: FLE_GDN_REPLAY is gone (upstream #31669)

# lines of the server log worth showing in the CI log
INTERESTING = (
    "load_backend",
    "backend",
    "CUDA",
    "system_info",
    "n_threads",
    "model loaded",
    "listening",
    "rror",
    "failed",
)


def log(msg):
    print("[smoke] " + msg, flush=True)


def fail(msg):
    print("[smoke] FAIL: " + msg, flush=True)
    sys.exit(1)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_model(dest):
    if dest.exists() and sha256_of(dest) == MODEL_SHA256:
        log("model already present: %s" % dest)
        return
    last = None
    for attempt in range(1, 7):
        url = MODEL_URLS[(attempt - 1) % len(MODEL_URLS)]
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fle-binaries-smoke"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
                shutil.copyfileobj(resp, out)
            got = sha256_of(dest)
            if got != MODEL_SHA256:
                raise RuntimeError("sha256 mismatch: %s" % got)
            log("model downloaded: %s (%d bytes, sha256 ok)" % (dest.name, dest.stat().st_size))
            return
        except Exception as exc:  # noqa: BLE001 - any failure is retried
            last = exc
            log("model download attempt %d failed: %s" % (attempt, exc))
            time.sleep(5 * attempt)
    fail("cannot fetch the smoke-test model: %s" % last)


def run(cmd, env=None, timeout=180):
    log("run: " + " ".join(str(c) for c in cmd))
    proc = subprocess.run(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=timeout,
        env=env,
        cwd=str(Path(cmd[0]).parent),
    )
    return proc.returncode, proc.stdout


def show(text, limit=60):
    lines = [ln for ln in text.splitlines() if ln.strip()]
    for ln in lines[:limit]:
        print("    " + ln, flush=True)
    if len(lines) > limit:
        print("    ... (%d more lines)" % (len(lines) - limit), flush=True)


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(method, url, body=None, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read()


def check_version(server, expect_commit):
    rc, out = run([server, "--version"])
    show(out)
    if rc != 0 or "version:" not in out:
        fail("--version (rc=%d)" % rc)
    if expect_commit and expect_commit[:7] not in out:
        fail("--version does not name the commit %s" % expect_commit[:7])
    log("OK  --version%s" % (" (commit %s)" % expect_commit[:7] if expect_commit else ""))


def check_help(server):
    rc, out = run([server, "--help"])
    if rc != 0:
        fail("--help (rc=%d)" % rc)
    for opt in FLE_OPTIONS:
        if opt not in out:
            fail("%s is missing in --help, this is not the FLE build" % opt)
    found = set()
    for p in Path(server).parent.iterdir():
        lib = p.suffix.lower() in (".so", ".dll") or ".so." in p.name
        if p.is_file() and lib and "llama" in p.name:
            data = p.read_bytes()
            found.update(m for m in FLE_MARKERS if m in data)
    missing = [m.decode() for m in FLE_MARKERS if m not in found]
    if missing:
        fail("%s not found in the libraries, this is not the FLE build" % ", ".join(missing))
    log("OK  --help runs, libraries carry %s (FLE build)" % ", ".join(m.decode() for m in FLE_MARKERS))


def check_recipes(server, work, required):
    """The recipes next to the program: the index lists them, `--recipe list` shows them and each one expands."""
    rdir = Path(server).parent / "recipes"
    index = rdir / "index.txt"
    if not index.exists():
        if required:
            fail("recipes/index.txt is missing in the package")
        log("--  no recipes in this package")
        return
    ids = [l.strip() for l in index.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    if not ids:
        fail("recipes/index.txt lists no recipe")
    rc, out = run([server, "--recipe", "list"])
    if rc != 0:
        show(out)
        fail("--recipe list (rc=%d)" % rc)
    for rid in ids:
        if not (rdir / (rid + ".toml")).exists():
            fail("recipes/%s.toml is listed in index.txt but missing" % rid)
        if rid not in out:
            show(out)
            fail("--recipe list does not show %s" % rid)
        # --recipe-vram picks the variant without asking the GPUs; the model files do not have to exist
        rc, out2 = run([server, "--recipe", rid, "--recipe-print", "--recipe-vram", "32", "--recipe-models", str(work / "no-models")])
        if rc != 0:
            show(out2)
            fail("--recipe %s --recipe-print (rc=%d)" % (rid, rc))
    log("OK  recipes: %s (index, --recipe list, --recipe-print)" % ", ".join(ids))


# The messages of the backend loader ("load_backend: loaded CPU backend from ...") are library messages: the
# log setting of the tools shows them from verbosity 4 on. The option has to come before --list-devices, which
# prints and exits as soon as it is parsed.
VERBOSE = ["-lv", "4"]


def diagnose_cpu_modules(server):
    """Why did no CPU backend module load? The loader of a release build is silent about it, so ask the modules."""
    import ctypes

    bin_dir = Path(server).parent
    modules = sorted(p for p in bin_dir.iterdir() if p.is_file() and "ggml-cpu-" in p.name
                     and p.suffix.lower() in (".dll", ".so"))
    log("diagnosis: %d CPU backend modules in %s" % (len(modules), bin_dir))
    for m in modules:
        try:
            lib = ctypes.CDLL(str(m))
        except OSError as exc:
            log("    %-34s cannot be loaded: %s" % (m.name, exc))
            continue
        try:
            score = lib.ggml_backend_score
            score.restype = ctypes.c_int
            log("    %-34s loads, ggml_backend_score() = %d" % (m.name, score()))
        except AttributeError:
            log("    %-34s loads, but it does not export ggml_backend_score" % m.name)
    if modules:
        # the loader reports errors for a backend that is named explicitly
        env = dict(os.environ)
        env["GGML_BACKEND_PATH"] = str(modules[0])
        rc, out = run([server] + VERBOSE + ["--list-devices"], env=env)
        log("diagnosis: GGML_BACKEND_PATH=%s" % modules[0].name)
        show(out)


def list_devices(server, env=None, want=None, tries=3):
    """--list-devices prints and exits at once. The log is written by a thread of its own and can be cut when the
    process exits (seen on Windows: the line "loaded CPU backend from ..." stopped after its time stamp), so a
    missing line is asked for again."""
    out = ""
    for attempt in range(1, tries + 1):
        rc, out = run([server] + VERBOSE + ["--list-devices"], env=env)
        if rc != 0:
            fail("--list-devices (rc=%d)" % rc)
        if want is None or want in out:
            break
        log("no '%s' in the output (attempt %d of %d; the log can be cut when the process exits)" % (want, attempt, tries))
    show(out)
    return out


def check_backends(server):
    """The backends are modules in the package directory. --list-devices only lists GPUs and the like; the loader
    messages show which modules were loaded. The server run below is the proof that a CPU backend works."""
    out = list_devices(server, want="loaded CPU backend")
    cpu = [ln for ln in out.splitlines() if "loaded CPU backend" in ln]
    cuda = "loaded" if "loaded CUDA backend" in out else "not loaded (expected without an NVIDIA driver)"
    if cpu:
        variant = cpu[0].rsplit(os.sep, 1)[-1].rsplit("/", 1)[-1].strip()
        log("OK  CPU backend variant loaded (%s); CUDA module: %s" % (variant, cuda))
    else:
        log("note: the loader message of the CPU backend was not shown, the server run decides; CUDA module: %s" % cuda)


def check_cuda_module_loads(server, stub_dir):
    """With a stub libcuda.so.1 the CUDA module can be dlopen()ed even without a GPU."""
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(stub_dir)
    out = list_devices(server, env=env, want="loaded CUDA backend")
    if "loaded CUDA backend" not in out:
        fail("the CUDA backend module did not load with a stub driver (unresolved symbols or missing libraries?)")
    log("OK  CUDA backend module loads with a stub driver (all symbols resolve)")


def check_basalt(bin_dir, stub_dir):
    """libfle-basalt.so ships next to libllama.so (the loader in src/fle-basalt.cpp looks there first). With a stub
    driver it is dlopen()ed in a child process (LD_LIBRARY_PATH has to be set before the process starts)."""
    lib = bin_dir / "libfle-basalt.so"
    if not lib.is_file():
        fail("libfle-basalt.so is missing in the package (built without -DFLE_BASALT_DECODE=ON?)")
    if not stub_dir:
        log("OK  libfle-basalt.so is in the package (not loaded: no stub driver given)")
        return "present"
    code = ("import ctypes, sys; l = ctypes.CDLL(sys.argv[1]); l.fle_basalt_version.restype = ctypes.c_char_p; "
            "print(l.fle_basalt_api_version(), l.fle_basalt_version().decode())")
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join([str(stub_dir), str(bin_dir)])
    r = subprocess.run([sys.executable, "-c", code, str(lib)], env=env, capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not r.stdout.strip():
        fail("libfle-basalt.so does not load with a stub driver: %s" % (r.stderr.strip() or r.stdout.strip())[-400:])
    api, _, text = r.stdout.strip().partition(" ")
    if not api.isdigit() or int(api) < 1:
        fail("libfle-basalt.so reports API version %r" % api)
    log("OK  libfle-basalt.so loads with a stub driver: API %s, %s" % (api, text))
    return "API %s" % api


def check_ui(base):
    """Information (and a warning in the CI log): is the web UI embedded? The assets are gzip-compressed in the
    binary, the server answers 415 to a client that does not accept gzip."""
    req = urllib.request.Request(base + "/", headers={"Accept-Encoding": "gzip"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            status, ctype, body = resp.status, resp.headers.get("Content-Type", ""), resp.read()
            if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                body = gzip.decompress(body)
    except urllib.error.HTTPError as exc:
        return "missing (HTTP %d)" % exc.code
    except Exception as exc:  # noqa: BLE001 - this check only informs
        return "unknown (%s)" % exc
    if status == 200 and "html" in ctype.lower() and b"<html" in body[:4096].lower():
        return "embedded (%d bytes of HTML)" % len(body)
    return "missing (status %d, %s)" % (status, ctype)


def check_server(server, model, log_path, n_predict):
    port = free_port()
    base = "http://127.0.0.1:%d" % port
    cmd = [server] + VERBOSE + ["-m", model, "--host", "127.0.0.1", "--port", str(port),
                                "-c", "256", "-np", "1", "-ngl", "0", "-t", "2", "--no-warmup"]
    log("start: " + " ".join(str(c) for c in cmd))
    logf = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen([str(c) for c in cmd], stdout=logf, stderr=subprocess.STDOUT,
                            cwd=str(Path(server).parent))
    ok = False
    ui = "unknown"
    err = None
    try:
        deadline = time.time() + 240
        while True:
            if proc.poll() is not None:
                err = "llama-server exited early (rc=%s)" % proc.returncode
                break
            if time.time() > deadline:
                err = "/health did not become ready within 240 s"
                break
            try:
                status, _, body = http("GET", base + "/health", timeout=5)
                if status == 200:
                    log("/health -> %s" % body.decode(errors="replace").strip())
                    break
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(1)

        if err is None:
            status, _, body = http("POST", base + "/completion", {
                "prompt": "Once upon a time",
                "n_predict": n_predict,
                "temperature": 0,
                "seed": 1,
                "cache_prompt": False,
                "stream": False,
            }, timeout=180)
            reply = json.loads(body.decode("utf-8", errors="replace"))
            content = reply.get("content", "")
            n_tok = reply.get("tokens_predicted", 0)
            log("/completion -> %d tokens: %r" % (n_tok, content))
            if status != 200 or not isinstance(content, str) or not content.strip() or n_tok < 1:
                err = "/completion gave no usable answer: %s" % reply
            elif n_tok != n_predict:
                log("note: %d tokens instead of %d (stopped early)" % (n_tok, n_predict))

        if err is None:
            ui = check_ui(base)
            log("web UI: %s" % ui)
            if not ui.startswith("embedded") and os.environ.get("GITHUB_ACTIONS"):
                print("::warning::the web UI is not embedded in this build: %s" % ui, flush=True)
            ok = True
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        logf.close()
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
        picked = [ln for ln in text.splitlines() if any(k in ln for k in INTERESTING)]
        log("server log, key lines (%d of %d):" % (min(len(picked), 80), len(text.splitlines())))
        show("\n".join(picked), limit=80)
    if not ok:
        diagnose_cpu_modules(server)
        fail(err or "server test")
    sysinfo = next((ln for ln in text.splitlines() if "system_info:" in ln), "")
    if "CPU :" not in sysinfo:
        diagnose_cpu_modules(server)
        fail("the server log names no CPU backend in system_info: %r" % sysinfo)
    features = cpu_features(sysinfo)
    log("OK  server /health + /completion on the CPU (CPU backend features: %s)" % " ".join(features))
    return ui, features


def cpu_features(sysinfo):
    """Names of the CPU features the backend in use reports ("CPU : SSE3 = 1 | AVX2 = 1 | ... |")."""
    part = sysinfo.split("CPU :", 1)[1] if "CPU :" in sysinfo else ""
    out = []
    for item in part.split("|"):
        name, _, value = item.partition("=")
        if value.strip() == "1":
            out.append(name.strip())
    return out


def main():
    # CI consoles on Windows are not UTF-8; never die on a printable character
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", required=True, help="directory of the extracted package")
    ap.add_argument("--work-dir", required=True, help="scratch directory (model, logs)")
    ap.add_argument("--expect-commit", default="", help="commit the binaries must report in --version")
    ap.add_argument("--cuda-stub-dir", help="directory with a stub libcuda.so.1 (Linux only)")
    ap.add_argument("--expect-basalt", action="store_true", help="libfle-basalt.so must be in the package (Linux)")
    ap.add_argument("--n-predict", type=int, default=16)
    ap.add_argument("--require-recipes", action="store_true", help="fail when the package carries no recipes/")
    ap.add_argument("--summary", help="append a short result line to this file (job summary)")
    args = ap.parse_args()

    bin_dir = Path(args.bin_dir).resolve()
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    server = bin_dir / exe
    if not server.exists():
        fail("%s not found" % server)

    log("python %s on %s" % (sys.version.split()[0], sys.platform))
    check_version(server, args.expect_commit)
    check_help(server)
    check_recipes(server, work, args.require_recipes)
    check_backends(server)
    model = work / "stories15M-q4_0.gguf"
    fetch_model(model)
    ui, features = check_server(server, model, work / "server.log", args.n_predict)
    if args.cuda_stub_dir:
        check_cuda_module_loads(server, Path(args.cuda_stub_dir).resolve())
    basalt = ""
    if args.expect_basalt:
        basalt = check_basalt(bin_dir, Path(args.cuda_stub_dir).resolve() if args.cuda_stub_dir else None)
    log("ALL OK")
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as f:
            f.write("- smoke test: version, FLE options, CPU server (/health, /completion, %d tokens) OK; "
                    "CPU backend features: %s; web UI %s%s%s\n" % (
                        args.n_predict, " ".join(features), ui,
                        "; CUDA module loads with a stub driver" if args.cuda_stub_dir else "",
                        "; libfle-basalt.so %s" % basalt if basalt else ""))


if __name__ == "__main__":
    main()
