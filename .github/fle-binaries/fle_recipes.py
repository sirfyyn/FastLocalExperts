#!/usr/bin/env python3
"""Recipes of an FLE release.

The folder `recipes/` of the repository holds one `<id>.toml` per recipe, in the format of FLE Link
(docs/fle/RECIPES.md). The release carries them twice:

  * inside both binary packages as `recipes/<id>.toml` plus `recipes/index.txt`, so that
    `llama-server --recipe ID` and `--recipe list` work next to the program, and
  * as one platform-independent archive `fle-<sha8>-recipes.tar.gz` (the folder `recipes/` with the same files), which
    FLE Link downloads without the engine; it is a release asset, so it is in `SHA256SUMS`, and the owner's signature
    of that list covers it.

  check  validate the folder (exit 1 on an error; warnings do not fail)
  pack   write the archive and print its SHA-256

Only the Python standard library is used. `check` needs Python 3.11 (tomllib); `pack` and the helpers that
package.py imports run on older versions too.
"""

import argparse
import gzip
import hashlib
import io
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

MAX_FILE = 256 * 1024
MAX_FILES = 64
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
TAG_RE = re.compile(r"^v\d+\.\d+(\.\d+)?$")
# the top-level keys of FLE Link's recipe format (flelink crates/flelink-core/src/recipe.rs, struct Recipe, deny_unknown_fields)
TOP_KEYS = {"id", "title", "name", "note", "summary", "license", "on_request", "model", "draft", "mmproj", "extra", "engine",
            "run", "requires", "chat", "measured"}
ENV_PREFIXES = ("FLE_", "GGML_", "LLAMA_")


def log(msg):
    print("[recipes] " + msg, flush=True)


def recipe_files(directory):
    """The recipe files of a folder, sorted by name."""
    return sorted(p for p in Path(directory).glob("*.toml") if p.is_file())


def index_text(files):
    """`index.txt`: one recipe id (the file name without `.toml`) per line, the list `--recipe list` reads."""
    return "".join(p.stem + "\n" for p in files)


def commit_time(repo, commit):
    try:
        out = subprocess.run(["git", "show", "-s", "--format=%ct", commit], cwd=repo, stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, text=True).stdout
        return int(out.strip().splitlines()[-1])
    except (ValueError, IndexError, OSError):
        return int(time.time())


def check(directory):
    """(errors, warnings) of a recipe folder."""
    import tomllib  # Python 3.11, imported here so that package.py can run on 3.10

    errors, warnings = [], []
    files = recipe_files(directory)
    if not files:
        errors.append("no recipe in %s" % directory)
    if len(files) > MAX_FILES:
        errors.append("%d recipes, at most %d" % (len(files), MAX_FILES))
    ids = {}
    for p in files:
        where = p.name
        if not NAME_RE.match(p.name):
            errors.append("%s: the file name may only have letters, digits, . _ -" % where)
        if p.stat().st_size > MAX_FILE:
            errors.append("%s: larger than %d bytes" % (where, MAX_FILE))
            continue
        text = p.read_text(encoding="utf-8")
        try:
            r = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            errors.append("%s: not valid TOML: %s" % (where, exc))
            continue
        rid = r.get("id")
        if rid != p.stem:
            errors.append("%s: id %r must equal the file name %r" % (where, rid, p.stem))
        if rid in ids:
            errors.append("%s: id %r is also in %s" % (where, rid, ids[rid]))
        ids[rid] = where
        for k in r:
            if k not in TOP_KEYS:
                errors.append("%s: unknown key %r" % (where, k))
        model = r.get("model", {})
        if not isinstance(model.get("repo"), str) or not model.get("repo"):
            errors.append("%s: [model] repo is missing" % where)
        if not model.get("files"):
            errors.append("%s: [model] files is missing" % where)
        eng = r.get("engine", {})
        if eng.get("line") not in ("moe", "dense"):
            errors.append("%s: [engine] line must be \"moe\" or \"dense\"" % where)
        mv = eng.get("min_version")
        if not isinstance(mv, str) or not TAG_RE.match(mv):
            errors.append("%s: [engine] min_version must be a release tag such as v1.5.2" % where)
        run = r.get("run", {})
        envs = [("run.env", run.get("env", {}))]
        for v in run.get("variant", []):
            envs.append(("run.variant.env", v.get("env", {})))
        for label, env in envs:
            for k in env:
                if not k.startswith(ENV_PREFIXES) or not re.match(r"^[A-Za-z0-9_]+$", k):
                    errors.append("%s: [%s] %s is not an engine variable (FLE_*, GGML_*, LLAMA_*)" % (where, label, k))
        keys = {x.get("key") for x in r.get("extra", [])}
        for m in re.finditer(r"\{extra:([^}]*)\}", text):
            if m.group(1) not in keys:
                errors.append("%s: {extra:%s} has no [[extra]] with that key" % (where, m.group(1)))
        sums = list(model.get("sha256", {}).items())
        sums += [(k, r[k].get("sha256", "")) for k in ("draft", "mmproj") if isinstance(r.get(k), dict)]
        sums += [("extra %s" % x.get("key"), x.get("sha256", "")) for x in r.get("extra", [])]
        for k, v in sums:
            if v and not re.match(r"^[0-9a-f]{64}$", str(v)):
                errors.append("%s: the sha256 of %s is %r, not a checksum: FLE Link would refuse the downloaded file" % (where, k, v))
        if "PENDING" in text:
            warnings.append("%s: still has a PENDING marker" % where)
    return errors, warnings


def build_archive(directory, out_dir, commit, repo_root="."):
    """Write fle-<sha8>-recipes.tar.gz (reproducible) and return (path, sha256, sha8)."""
    files = recipe_files(directory)
    sha8 = commit[:8]
    name = "fle-%s-recipes.tar.gz" % sha8
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / name
    mtime = commit_time(repo_root, commit)

    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tar:
            entries = [("recipes/index.txt", index_text(files).encode("utf-8"))]
            entries += [("recipes/" + p.name, p.read_bytes()) for p in files]
            for arc, data in sorted(entries):
                ti = tarfile.TarInfo(arc)
                ti.size, ti.mode, ti.mtime = len(data), 0o644, mtime
                ti.uid = ti.gid = 0
                ti.uname = ti.gname = "root"
                tar.addfile(ti, io.BytesIO(data))
    out.write_bytes(raw.getvalue())
    digest = hashlib.sha256(raw.getvalue()).hexdigest()
    return out, digest, sha8


def cmd_check(args):
    errors, warnings = check(args.dir)
    for w in warnings:
        print("::warning::%s" % w if os.environ.get("GITHUB_ACTIONS") else "warning: " + w)
    for e in errors:
        print("::error::%s" % e if os.environ.get("GITHUB_ACTIONS") else "error: " + e)
    n = len(recipe_files(args.dir))
    log("%d recipes, %d errors, %d warnings" % (n, len(errors), len(warnings)))
    return 1 if errors else 0


def cmd_pack(args):
    errors, _ = check(args.dir)
    if errors:
        for e in errors:
            log("error: " + e)
        return 1
    out, digest, sha8 = build_archive(args.dir, args.out_dir, args.commit, args.repo_root)
    log("archive : %s (%d bytes)" % (out.name, out.stat().st_size))
    log("sha256  : %s" % digest)
    for p in recipe_files(args.dir):
        log("    recipes/%s" % p.name)
    gh = os.environ.get("GITHUB_OUTPUT")
    if gh:
        with open(gh, "a", encoding="utf-8") as f:
            f.write("file=%s\nsha256=%s\nsha8=%s\n" % (out.name, digest, sha8))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("### %s\n\n| | |\n|---|---|\n| sha256 | `%s` |\n| recipes | %s |\n\n" % (
                out.name, digest, ", ".join(p.stem for p in recipe_files(args.dir))))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="validate a recipe folder")
    c.add_argument("--dir", default="recipes")
    c.set_defaults(fn=cmd_check)
    p = sub.add_parser("pack", help="write fle-<sha8>-recipes.tar.gz")
    p.add_argument("--dir", default="recipes")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--commit", required=True, help="full commit sha the release is built from")
    p.add_argument("--repo-root", default=".")
    p.set_defaults(fn=cmd_pack)
    args = ap.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
