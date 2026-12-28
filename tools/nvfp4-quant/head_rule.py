#!/usr/bin/env python3
"""head_rule.py - writes the stop rule of a draft head into the head's own GGUF file, so that head and rule cannot be mixed up.

  python3 head_rule.py write HEAD.gguf OUT.gguf --t1 RULE_T1.txt [--t0 RULE_T0.txt] [--name TEXT] [--set KEY=TEXT ...] [--drop KEY ...]
  python3 head_rule.py show FILE.gguf
  python3 head_rule.py meta IN.gguf OUT.gguf [--set KEY=TEXT ...] [--drop KEY ...]      (any GGUF file: other metadata, same tensors)
  python3 head_rule.py check FILE.gguf --source HEAD.gguf [--t1 RULE_T1.txt] [--t0 RULE_T0.txt]

The rule files are the ones FLE_WURF_REGEL and FLE_WURF_REGEL_T0 take: "td <x>", "schwelle <x>", "vorab <x>" and one line of six weights per draft step.  They are checked and
stored as the strings fle.wurf.regel (sampling) and fle.wurf.regel_t0 (temperature 0).  FLE 2.2 reads them when it loads the head; the two variables still win over them.
Older versions and other programs ignore the two keys.  The tensors are copied byte for byte; the source is not changed.  Only the standard library.
"""
import argparse, hashlib, math, os, struct

K1, K0 = "fle.wurf.regel", "fle.wurf.regel_t0"
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def rule(path):
    """the file as FLE reads it (fle_wurf_regel in common/speculative.cpp), refused when a line would be skipped there"""
    out, steps, seen = [], 0, set()
    for z in open(path, encoding="utf-8"):
        z = z.split("#")[0].strip()
        if not z:
            continue
        w = z.split()
        if w[0] in ("td", "schwelle", "vorab"):
            x = float(w[1])
            if len(w) != 2 or w[0] in seen or not math.isfinite(x) or (w[0] == "td" and x <= 0) or (w[0] != "td" and not 0 <= x < 1):
                raise SystemExit(f"{path}: {z!r}")
            seen.add(w[0])
        else:
            v = [float(x) for x in w]
            if len(v) != 6 or not all(math.isfinite(x) and abs(x) < 100 for x in v):
                raise SystemExit(f"{path}: {z!r} is not a line of six weights")
            steps += 1
        out.append(" ".join(w))
    if steps == 0 or "vorab" not in seen:
        raise SystemExit(f"{path}: {steps} steps, needs at least one and a line 'vorab <x>'")
    return "\n".join(out) + "\n", steps


class Head:
    """raw parts of a GGUF file: entries [(key, bytes of key + type + value)], infos (the tensor table as it is), data (start of the tensor data)"""
    def __init__(s, path):
        s.path, s.size = path, os.path.getsize(path)
        s.f = open(path, "rb")
        if s.f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        s.ver, s.nt, nk = struct.unpack("<IQQ", s.f.read(20))
        if s.ver not in (2, 3):
            raise SystemExit(f"{path}: GGUF version {s.ver}")
        s.kv, s.align = [], 32
        for _ in range(nk):
            a = s.f.tell()
            k = s.st().decode()
            t = s.u("I")
            v = s.skip(t)
            e = s.f.tell()
            s.f.seek(a)
            s.kv.append((k, s.f.read(e - a), v))
            if k == "general.alignment":
                s.align = v
        a = s.f.tell()
        for _ in range(s.nt):
            s.st()
            s.f.seek(8 * s.u("I") + 12, 1)
        e = s.f.tell()
        s.f.seek(a)
        s.infos = s.f.read(e - a)
        s.data = (e + s.align - 1) // s.align * s.align

    def u(s, c):
        return struct.unpack("<" + c, s.f.read(struct.calcsize("<" + c)))[0]

    def st(s):
        return s.f.read(s.u("Q"))

    def skip(s, t):
        if t == 4:
            return s.u("I")
        if t in SIZE:
            s.f.seek(SIZE[t], 1)
            return None
        if t == 8:
            return s.st().decode("utf-8", "replace")
        if t != 9:
            raise SystemExit(f"{s.path}: metadata type {t}")
        et, n = s.u("I"), s.u("Q")
        if et in SIZE:
            s.f.seek(SIZE[et] * n, 1)
        else:
            for _ in range(n):
                s.skip(et)
        return None


def text(k, v):
    k, v = k.encode(), v.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<IQ", 8, len(v)) + v


def digest(h):
    """SHA-256 of the tensor table and the tensor data"""
    d = hashlib.sha256(h.infos)
    h.f.seek(h.data)
    while b := h.f.read(1 << 22):
        d.update(b)
    return d.hexdigest()


def write(a):
    h = Head(a.head)
    new = {K1: rule(a.t1)} if a.t1 else {}
    if a.t0:
        new[K0] = rule(a.t0)
    put = {k: v[0] for k, v in new.items()}
    if a.name:
        put["general.name"] = a.name
    for x in a.set:
        k, _, v = x.partition("=")
        put[k] = v
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists already")
    drop = set(a.drop) | set(put) | ({K1, K0} if new else set())
    if lost := set(a.drop) - {k for k, *_ in h.kv}:
        raise SystemExit(f"{a.head} has no {', '.join(sorted(lost))}")
    kv = [b for k, b, _ in h.kv if k not in drop] + [text(k, v) for k, v in put.items()]
    head = b"GGUF" + struct.pack("<IQQ", h.ver, h.nt, len(kv)) + b"".join(kv) + h.infos
    head += bytes(-len(head) % h.align)
    tmp = a.out + ".part"
    h.f.seek(h.data)
    with open(tmp, "xb") as f:
        f.write(head)
        while b := h.f.read(1 << 22):
            f.write(b)
        f.flush()
        os.fsync(f.fileno())
    assert os.path.getsize(tmp) == len(head) + h.size - h.data
    os.rename(tmp, a.out)
    print(f"{a.out}: {', '.join([f'{k} with {v[1]} steps' for k, v in new.items()] + [f'{k} set' for k in put if k not in new] + [f'{k} dropped' for k in a.drop])}, {os.path.getsize(a.out)} bytes")


def show(a):
    h = Head(a.file)
    for k, b, v in h.kv:
        if k.startswith("fle.") or k == "general.name":
            print(k, "(number or array)" if v is None else "= " + str(v).rstrip().replace("\n", "\n    "))


def check(a):
    h, s = Head(a.file), Head(a.source)
    d = {k: v for k, _, v in h.kv}
    bad = []
    for f, k in ((a.t1, K1), (a.t0, K0)):
        if f and d.get(k) != rule(f)[0]:
            bad.append(f"{k} is not {f}")
    if (h.nt, h.size - h.data) != (s.nt, s.size - s.data) or digest(h) != digest(s):
        bad.append("the tensors differ")
    lost = [k for k, *_ in s.kv if k not in d]
    if bad:
        raise SystemExit(f"{a.file}: " + "; ".join(bad))
    f = hashlib.sha256()
    h.f.seek(0)
    while b := h.f.read(1 << 22):
        f.update(b)
    print(f"{a.file}: tensors equal to {a.source}, rules as given{', dropped ' + ', '.join(lost) if lost else ''}, {h.size} bytes, sha256 {f.hexdigest()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    q = p.add_subparsers(dest="cmd", required=True)
    w = q.add_parser("write")
    w.add_argument("head"); w.add_argument("out"); w.add_argument("--t1", required=True); w.add_argument("--t0"); w.add_argument("--name")
    w.add_argument("--set", action="append", default=[]); w.add_argument("--drop", action="append", default=[])
    m = q.add_parser("meta")
    m.add_argument("head"); m.add_argument("out"); m.add_argument("--set", action="append", default=[]); m.add_argument("--drop", action="append", default=[])
    m.set_defaults(t1=None, t0=None, name=None)
    c = q.add_parser("show"); c.add_argument("file")
    c = q.add_parser("check"); c.add_argument("file"); c.add_argument("--source", required=True); c.add_argument("--t1"); c.add_argument("--t0")
    a = p.parse_args()
    {"write": write, "meta": write, "show": show, "check": check}[a.cmd](a)
