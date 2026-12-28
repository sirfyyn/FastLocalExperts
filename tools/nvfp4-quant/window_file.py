#!/usr/bin/env python3
"""window_file.py - the decode windows' NVFP4 matrices (FLE_BASALT_DENSE_FP4) as one small file of their own.

  python3 window_file.py build SOURCE.gguf OUT [--parts 3|7] [--model MAIN.gguf] [--name TEXT]
  python3 window_file.py check OUT [--source SOURCE.gguf]

SOURCE is a GGUF file (or the first part of a split one) that holds blk.N.{attn_qkv,attn_gate,ssm_out,attn_q,attn_output}.weight in NVFP4 with their .scale tensors.
Only these tensors are copied, byte for byte; nothing else of the source gets into the output, no other part of it is needed.  --parts as FLE_BASALT_DENSE_FP4_TEILE:
1 the GDN layers' projections, 2 attn_q, 4 attn_output.  --model: the file the matrices belong to; its name, size and the SHA-256 of its header are noted
(fle.window.model*).  The output is a GGUF container of the architecture "fle-window": no program takes it for a model.

Only the standard library; memory: one tensor.  `check` reads the file back like FLE's loader does and compares every byte with the source.
"""
import argparse, hashlib, os, re, struct, sys

NVFP4, F32 = 40, 0
ROLES = {"attn_qkv": 1, "attn_gate": 1, "ssm_out": 1, "attn_q": 2, "attn_output": 4}
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Gguf:
    """header of a GGUF file: kv {key: value} (arrays only as their length), tensors {name: (ne, type, offset)}, data (start of the data), size of the header"""
    def __init__(s, path):
        s.path = path
        s.f = open(path, "rb")
        if s.f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        if s.u("I") not in (2, 3):
            raise SystemExit(f"{path}: unknown GGUF version")
        nt, nk = s.u("Q"), s.u("Q")
        s.kv, s.t = {}, {}
        for _ in range(nk):
            k = s.st()
            s.kv[k] = s.val(s.u("I"))
        for _ in range(nt):
            n = s.st()
            ne = tuple(s.u("Q") for _ in range(s.u("I")))
            ty = s.u("I")
            s.t[n] = (ne, ty, s.u("Q"))
        al = s.kv.get("general.alignment", 32)
        s.head = s.f.tell()
        s.data = (s.head + al - 1) // al * al
        s.align = al

    def u(s, c):
        b = s.f.read(struct.calcsize("<" + c))
        if len(b) != struct.calcsize("<" + c):
            raise SystemExit(f"{s.path}: ends in its header")
        return struct.unpack("<" + c, b)[0]

    def st(s):
        return s.f.read(s.u("Q")).decode("utf-8", "replace")

    def val(s, t):
        if t in FMT:
            return s.u(FMT[t])
        if t == 8:
            return s.st()
        if t != 9:
            raise SystemExit(f"{s.path}: metadata type {t}")
        et, n = s.u("I"), s.u("Q")
        if et in FMT:
            s.f.seek(struct.calcsize("<" + FMT[et]) * n, 1)
        else:
            for _ in range(n):
                s.val(et)
        return n

    def read(s, name):
        ne, ty, off = s.t[name]
        n = nbytes(ne, ty)
        s.f.seek(s.data + off)
        b = s.f.read(n)
        if len(b) != n:
            raise SystemExit(f"{s.path}: too short for {name}")
        return b


def nbytes(ne, ty):
    n = 1
    for x in ne:
        n *= x
    if ty == F32:
        return 4 * n
    if ty == NVFP4:
        if ne[0] % 64:
            raise SystemExit(f"NVFP4 rows of {ne[0]} values")
        return n // 64 * 36
    raise SystemExit(f"unexpected tensor type {ty}")


def kvs(d):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    out = b""
    for k, v in d:
        out += s(k)
        if isinstance(v, str):
            out += struct.pack("<I", 8) + s(v)
        elif isinstance(v, int):
            out += struct.pack("<IQ", 10, v) if v > 0xffffffff else struct.pack("<II", 4, v)
        else:
            raise SystemExit(f"value of {k}")
    return out


def wanted(g, parts):
    """(name, role) of the matrices in layer order, each with its scale"""
    out = []
    for n, (ne, ty, _) in g.t.items():
        m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", n)
        if m and ty == NVFP4 and ROLES.get(m[2], 0) & parts:
            if n[:-6] + "scale" not in g.t:
                raise SystemExit(f"{g.path}: {n} has no .scale tensor")
            out.append((int(m[1]), list(ROLES).index(m[2]), n[:-7]))
    return [x[2] for x in sorted(out)]


def build(a):
    g = Gguf(a.source)
    names = wanted(g, a.parts)
    gdn = [n for n in names if n.endswith("attn_qkv")]
    if not names or len([n for n in names if n.endswith("attn_gate")]) != len(gdn) or len([n for n in names if n.endswith("ssm_out")]) != len(gdn):
        raise SystemExit(f"{a.source}: the GDN projections are not complete ({len(names)} matrices)")
    meta = [("general.architecture", "fle-window"), ("general.type", "window"), ("general.name", a.name or "NVFP4 projections of the decode windows"), ("general.license", "apache-2.0"),
            ("general.quantization_version", 2), ("fle.window.version", 1), ("fle.window.parts", a.parts), ("fle.window.matrices", len(names))]
    if a.model:
        m = Gguf(a.model)
        m.f.seek(0)
        meta += [("fle.window.model", os.path.basename(a.model)), ("fle.window.model_size", os.path.getsize(a.model)), ("fle.window.model_header_sha256", hashlib.sha256(m.f.read(m.data)).hexdigest())]
    for k in ("fle.dense.rule",):
        if isinstance(g.kv.get(k), str):
            meta.append((k, g.kv[k]))
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists already")
    order = [n + e for n in names for e in (".weight", ".scale")]
    infos, off = b"", 0
    for n in order:
        ne, ty, _ = g.t[n]
        b = n.encode()
        infos += struct.pack("<Q", len(b)) + b + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne) + struct.pack("<IQ", ty, off)
        off += (nbytes(ne, ty) + 31) // 32 * 32
    head = b"GGUF" + struct.pack("<IQQ", 3, len(order), len(meta)) + kvs(meta) + infos
    head += bytes(-len(head) % 32)
    tmp = a.out + ".part"
    with open(tmp, "xb") as f:
        f.write(head)
        for n in order:
            b = g.read(n)
            f.write(b)
            f.write(bytes(-len(b) % 32))
        f.flush()
        os.fsync(f.fileno())
    assert os.path.getsize(tmp) == len(head) + off
    os.rename(tmp, a.out)
    print(f"{a.out}: {len(names)} matrices (parts {a.parts}), {len(head) + off} bytes")


def check(a):
    g = Gguf(a.out)
    s = Gguf(a.source) if a.source else None
    names = wanted(g, 7)
    n_ok = 0
    end = 0
    for n in names:
        for e in (".weight", ".scale"):
            b = g.read(n + e)
            end = max(end, g.data + g.t[n + e][2] + len(b))
            if e == ".scale":
                v = struct.unpack("<f", b)[0]
                if not (v > 0 and v < 1e6):
                    raise SystemExit(f"{n}: scale {v}")
            if s is not None and (s.t[n + e][:2] != g.t[n + e][:2] or s.read(n + e) != b):
                raise SystemExit(f"{n + e} differs from the source")
        n_ok += 1
    if len(g.t) != 2 * len(names):
        raise SystemExit("tensors that do not belong here")
    if os.path.getsize(a.out) < end:
        raise SystemExit("the file is too short")
    h = hashlib.sha256()
    with open(a.out, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    print(f"{a.out}: {n_ok} matrices{' equal to the source byte for byte' if s else ''}, parts {g.kv.get('fle.window.parts')}, {os.path.getsize(a.out)} bytes, sha256 {h.hexdigest()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q = p.add_subparsers(dest="cmd", required=True)
    b = q.add_parser("build")
    b.add_argument("source"); b.add_argument("out"); b.add_argument("--parts", type=int, default=3, choices=(1, 2, 3, 5, 6, 7)); b.add_argument("--model"); b.add_argument("--name")
    c = q.add_parser("check")
    c.add_argument("out"); c.add_argument("--source")
    a = p.parse_args()
    {"build": build, "check": check}[a.cmd](a)
