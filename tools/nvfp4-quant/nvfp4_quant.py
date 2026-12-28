#!/usr/bin/env python3
"""nvfp4_quant.py - a GGUF whose routed experts are GGML_TYPE_NVFP4, rounded ONCE from a BF16 GGUF; everything else is copied byte for byte
from a finished (release) GGUF.

  build    write the file                 nvfp4_quant.py build  --release REL.gguf --bf16 BF16.gguf --out OUT.gguf --rule gptq --stats DIR
  verify   check a finished file          nvfp4_quant.py verify --out OUT.gguf --bf16 BF16.gguf --release REL.gguf
  compare  rounding rules on some experts nvfp4_quant.py compare --release REL.gguf --bf16 BF16.gguf --layers 20 --experts 0-7 [--stats DIR]

What is written, per layer N in --layers (default: every trunk layer):
  blk.N.ffn_{gate,up,down}_exps.weight   NVFP4: 64 values in 36 bytes (ggml's block_nvfp4: 4 UE4M3 scales, then 32 code bytes; group s of 16
                                         values keeps value j in the low and value j + 8 in the high nibble of byte 4 + 8 s + j)
  blk.N.ffn_{gate,up,down}_exps.scale    F32 [n_expert]: the matrix scale of each expert (llama.cpp loads it for every architecture)
The MTP block (blk.40 in Tess) keeps the release tensors: with an external draft model (-md) the loader skips that block, and a .scale tensor
nobody asks for ends in "wrong number of tensors".

Rules (--rule):
  amax   scale amax / 6 per 16 values, no matrix scale: what ggml's quantizer does (for comparison only)
  lsq    matrix scale amax / (6 x 448); per 16 values the UE4M3 scale of least squared error among half to four times amax / 6; no data needed
  wlsq   the same, each column's error weighed by the mean square of that expert's input (--imatrix, or --stats)
  gptq   wlsq plus error feedback: columns are rounded in order and each one's error moves the columns not yet rounded through the inverse
         Cholesky factor of the input's second moment (--stats); then --sweeps passes of coordinate descent on the same error, scales fixed

Statistics:
  --imatrix FILE   llama-imatrix GGUF (per expert sums of squares)
  --stats DIR      activations recorded by fle-kl-aktiv: LNN.gu.x.f16 / LNN.d.x.f16 (inputs of gate/up and of down), .ids.i32, .meta
  --stats FILE.npz Basalt's tools/convert/qwen4_expert_stats.py (x2, h2, n, cx, ch, hh per layer); needs numpy

The file is written as OUT.part with a state file beside it: an interrupted run continues where it stopped (same options, same sources).
Memory stays at a few GB plus the page cache; torch is the only dependency.  The CPU is the default, a GPU is used only when named.

The rounding rules follow Basalt's converter (https://github.com/jesdga95/basalt, tools/convert/nvfp4_gptq_cuda.py, checkpoint_qwen35.py,
checkpoint_experts.py, version 0.10.0), MIT License, Copyright (c) 2026 Jesús Gulfo (see third_party/basalt/LICENSE and NOTICE), rewritten for
stacked GGUF tensors.  FLE's changes: gate and up share one factorisation, each expert's own second moment also for gate and up, a layer prior
and damping as options, columns taken in groups ordered by their energy, coordinate descent afterwards.  MIT like the rest of FLE.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys
import time

import torch

F32, F16, Q8_0, Q4_K, Q5_K, BF16, NVFP4 = 0, 1, 8, 12, 13, 30, 40
# ggml type -> (values per block, bytes per block); only what a copy or a comparison can meet
BLOCK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144),
         13: (256, 176), 14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110),
         22: (256, 82), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 40: (64, 36)}
TYPE_NAME = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 21: "IQ3_S", 23: "IQ4_XS", 30: "BF16", 40: "NVFP4"}
FTYPE_NVFP4 = 39            # LLAMA_FTYPE_MOSTLY_NVFP4
ROLES = ("gate", "up", "down")
KV_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
KV_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
COPY = 16 << 20


def die(msg):
    sys.exit("nvfp4_quant: " + msg)


# ---------------------------------------------------------------------------------------------------------------------------- GGUF
class Tensor:
    def __init__(self, name, ne, typ, off):
        self.name, self.ne, self.typ, self.off = name, ne, typ, off
        if typ not in BLOCK:
            die(f"{name}: ggml type {typ} is not in this tool's size table")
        bs, by = BLOCK[typ]
        n = 1
        for x in ne:
            n *= x
        if ne[0] % bs:
            die(f"{name}: row length {ne[0]} is not a multiple of the block size {bs}")
        self.nbytes = n // bs * by


class Gguf:
    """The header of a GGUF file (v3, little endian): key/value pairs with their raw bytes, tensor table; data by pread."""

    def __init__(self, path):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY)
        self.size = os.fstat(self.fd).st_size
        want = 32 << 20
        while True:
            self.buf = os.pread(self.fd, min(want, self.size), 0)
            try:
                self._parse()
                break
            except (struct.error, IndexError):
                if len(self.buf) >= self.size:
                    die(f"{path}: truncated GGUF header")
                want *= 4
        self.header_sha = hashlib.sha256(self.buf[:self.data]).hexdigest()
        self.buf = None

    def _r(self, f):
        v = struct.unpack_from("<" + f, self.buf, self.o)[0]
        self.o += struct.calcsize("<" + f)
        return v

    def _s(self):
        n = self._r("Q")
        if self.o + n > len(self.buf):
            raise IndexError
        v = self.buf[self.o:self.o + n]
        self.o += n
        return v.decode("utf-8", "replace")

    def _val(self, t):
        if t == 8:
            return self._s()
        if t == 9:
            et, n = self._r("I"), self._r("Q")
            if et == 8:
                for _ in range(n):
                    self._s()
            else:
                self.o += KV_SIZE[et] * n
                if self.o > len(self.buf):
                    raise IndexError
            return None
        return self._r(KV_FMT[t])

    def _parse(self):
        self.o = 0
        if self.buf[:4] != b"GGUF":
            die(f"{self.path}: not a GGUF file")
        self.o = 4
        self.version = self._r("I")
        if self.version != 3:
            die(f"{self.path}: GGUF version {self.version}, expected 3")
        nt, nk = self._r("Q"), self._r("Q")
        self.kv, self.values = [], {}
        for _ in range(nk):
            a = self.o
            k = self._s()
            t = self._r("I")
            v = self._val(t)
            self.kv.append((k, self.buf[a:self.o]))
            self.values[k] = v
        self.align = self.values.get("general.alignment", 32)
        self.tensors = {}
        for _ in range(nt):
            n = self._s()
            nd = self._r("I")
            ne = [self._r("Q") for _ in range(nd)]
            t = self._r("I")
            self.tensors[n] = Tensor(n, ne, t, self._r("Q"))
        self.data = (self.o + self.align - 1) // self.align * self.align

    def read(self, t, off=0, n=None):
        n = t.nbytes - off if n is None else n
        out = bytearray(n)
        mv, p = memoryview(out), 0
        while p < n:
            got = os.preadv(self.fd, [mv[p:]], self.data + t.off + off + p) if hasattr(os, "preadv") else 0
            if got <= 0:
                die(f"{self.path}: short read in {t.name}")
            p += got
        return out

    def complete(self):
        end = max(self.data + t.off + t.nbytes for t in self.tensors.values())
        return self.size >= end, end


def kv_string(key, val):
    k, v = key.encode(), val.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<IQ", 8, len(v)) + v


def kv_u32(key, val):
    k = key.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<II", 4, val)


def expert_tensors(g, layer):
    """gate, up, down of a layer; dies unless the shapes are FLE's stacked ones"""
    out = {}
    for r in ROLES:
        n = f"blk.{layer}.ffn_{r}_exps.weight"
        if n not in g.tensors:
            die(f"{g.path}: no tensor {n}")
        out[r] = g.tensors[n]
    gt, ut, dt = (out[r].ne for r in ROLES)
    if len(gt) != 3 or gt != ut or dt != [gt[1], gt[0], gt[2]] or gt[0] % 64 or gt[1] % 64:
        die(f"blk.{layer}: unexpected expert shapes {gt} {ut} {dt}")
    return out


# --------------------------------------------------------------------------------------------------------------------------- NVFP4
E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.)
UE4M3 = [(c & 7) * 2. ** -9 if c < 8 else (1 + (c & 7) / 8) * 2. ** ((c >> 3) - 7) for c in range(127)]
STEPS = sorted(range(-8, 17), key=abs)       # UE4M3 codes tried around amax / 6: half to four times that scale (ties: the nearer one)
_TAB = {}


def tables(dev):
    if dev not in _TAB:
        _TAB[dev] = (torch.tensor(UE4M3, dtype=torch.float32, device=dev), torch.tensor(E2M1, dtype=torch.float32, device=dev))
    return _TAB[dev]


def ue4m3_round(x):
    """Non-negative float -> the nearest finite UE4M3 code, ties to the even code."""
    ue, _ = tables(x.device)
    x = torch.clamp(x, max=448.0)
    i = torch.clamp(torch.searchsorted(ue, x.contiguous()), 1, 126)
    lo, hi = ue[i - 1], ue[i]
    up = (x - lo > hi - x) | ((x - lo == hi - x) & (i % 2 == 0))
    return torch.where(up, i, i - 1)


def e2m1_round(x):
    """Float -> the nearest E2M1 code (sign in bit 3, no negative zero), ties to the even code."""
    a = x.abs()
    c = ((a > 0.25).to(torch.uint8) + (a >= 0.75) + (a > 1.25) + (a >= 1.75) + (a > 2.5) + (a >= 3.5) + (a > 5.0)).to(torch.uint8)
    return c | torch.where((x < 0) & (c > 0), 8, 0).to(torch.uint8)


def inverse(sd):
    return torch.where(sd > 0, 1.0 / torch.where(sd > 0, sd, torch.ones_like(sd)), torch.zeros_like(sd))


def matrix_scale(w, headroom=1.0):
    """w [E, rows, K] -> the FP32 scale of each matrix: its amax maps to E2M1 6 at the largest UE4M3 scale divided by headroom."""
    amax = w.abs().amax(dim=(1, 2))
    return torch.where(amax > 0, amax * headroom / 2688.0, torch.ones_like(amax))


def scale_codes(g, gs, cw):
    """g [E, rows, G, 16], gs [E, rows], cw [E, G, 16] or None -> the UE4M3 code of least (weighted) squared error of each group."""
    ue, e2 = tables(g.device)
    gsb = gs[:, :, None]
    c0 = ue4m3_round(g.abs().amax(-1) / (6.0 * gsb))
    best_err = best = None
    for d in STEPS:
        c = torch.clamp(c0 + d, 0, 126)
        sd = ue[c] * gsb
        q = e2m1_round(g * inverse(sd)[..., None])
        e = (e2[q.long()] * sd[..., None] - g) ** 2
        err = (e if cw is None else e * cw[:, None]).sum(-1)
        if best_err is None:
            best_err, best = err, c
        else:
            b = err < best_err
            best_err, best = torch.where(b, err, best_err), torch.where(b, c, best)
    return best


def round_rows(w, gs, cw=None):
    """w [E, rows, K], gs [E, rows], cw [E, K] or None -> (codes [E, rows, K], scale codes [E, rows, K / 16])."""
    e, r, k = w.shape
    ue, _ = tables(w.device)
    codes = torch.empty((e, r, k), dtype=torch.uint8, device=w.device)
    sc = torch.empty((e, r, k // 16), dtype=torch.uint8, device=w.device)
    step = max(1, (4 << 20) // (e * k))          # a few million values at a time: stays in the cache of a CPU, small on a GPU
    if w.is_cuda:
        step = max(1, (32 << 20) // (e * k))
    c16 = None if cw is None else cw.reshape(e, k // 16, 16)
    for a in range(0, r, step):
        b = min(r, a + step)
        g = w[:, a:b].reshape(e, b - a, k // 16, 16)
        s = scale_codes(g, gs[:, a:b], c16)
        sc[:, a:b] = s.to(torch.uint8)
        codes[:, a:b] = e2m1_round(g * inverse(ue[s] * gs[:, a:b, None])[..., None]).reshape(e, b - a, k)
    return codes, sc


def round_amax(w):
    """ggml's own rule (quantize_row_nvfp4_ref): scale amax / 6 per group, no matrix scale."""
    e, r, k = w.shape
    ue, _ = tables(w.device)
    g = w.reshape(e, r, k // 16, 16)
    s = ue4m3_round(g.abs().amax(-1) / 6.0)
    return e2m1_round(g * inverse(ue[s])[..., None]).reshape(e, r, k), s.to(torch.uint8)


def group_order(h):
    """The groups of 16 columns by falling input energy: [E, K] column permutation (groups stay whole, they share a scale)."""
    e, k = h.shape[0], h.shape[1]
    d = torch.diagonal(h, dim1=1, dim2=2).reshape(e, k // 16, 16).sum(-1)
    g = torch.argsort(d, dim=1, descending=True, stable=True)
    return (g[:, :, None] * 16 + torch.arange(16, device=h.device)).reshape(e, k), g


def round_gptq(w, h, gs, damp, order, block=128):
    """Error feedback: w [E, rows, K] float32, h [E, K, K] float64 (second moment of each matrix's input), gs [E, rows]."""
    ue, e2 = tables(w.device)
    e, r, k = w.shape
    h = h.clone()
    if order:
        pc, pg = group_order(h)
        h = torch.gather(torch.gather(h, 1, pc[:, :, None].expand(e, k, k)), 2, pc[:, None, :].expand(e, k, k))
        w = torch.gather(w, 2, pc[:, None, :].expand(e, r, k))
    else:
        w = w.clone()
    dg0 = torch.diagonal(h, dim1=1, dim2=2)
    dg0[dg0 <= 0] = 1.0                          # a column no input ever used
    h += damp * dg0.mean(-1)[:, None, None] * torch.eye(k, dtype=h.dtype, device=h.device)
    dg = torch.diagonal(h, dim1=1, dim2=2).to(torch.float32)
    hinv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    del h
    u = torch.linalg.cholesky(hinv).mT.to(torch.float32).contiguous()     # upper triangular, hinv = uT u
    del hinv
    codes = torch.empty((e, r, k), dtype=torch.uint8, device=w.device)
    scales = torch.empty((e, r, k // 16), dtype=torch.uint8, device=w.device)
    for i1 in range(0, k, block):
        i2 = min(i1 + block, k)
        w1 = w[:, :, i1:i2].clone()
        e1 = torch.zeros_like(w1)
        ub = u[:, i1:i2, i1:i2]
        for i in range(i2 - i1):
            c = i1 + i
            if c % 16 == 0:
                sc = scale_codes(w1[:, :, i:i + 16][:, :, None, :], gs, dg[:, None, c:c + 16])[:, :, 0]
                scales[:, :, c // 16] = sc.to(torch.uint8)
                sd = ue[sc] * gs
                inv = inverse(sd)
            q = e2m1_round(w1[:, :, i] * inv)
            codes[:, :, c] = q
            err = (w1[:, :, i] - e2[q.long()] * sd) / ub[:, i, i][:, None]
            w1[:, :, i:] -= err[:, :, None] * ub[:, None, i, i:]
            e1[:, :, i] = err
        if i2 < k:
            w[:, :, i2:] -= torch.bmm(e1, u[:, i1:i2, i2:])
    if order:
        c2, s2 = torch.empty_like(codes), torch.empty_like(scales)
        c2.scatter_(2, pc[:, None, :].expand(e, r, k), codes)
        s2.scatter_(2, pg[:, None, :].expand(e, r, k // 16), scales)
        codes, scales = c2, s2
    return codes, scales


def descend(w, codes, sc, gs, h, damp, sweeps, block=128):
    """Coordinate descent after round_gptq, scales fixed: every value moves to the code that lowers tr((W - Q) H (W - Q)T) given all others.
    Changes codes in place. H is damped as in round_gptq; the gradient is brought up to date a block at a time."""
    ue, e2 = tables(w.device)
    e, r, k = w.shape
    dg = torch.diagonal(h, dim1=1, dim2=2)
    h = (h + damp * dg.mean(-1)[:, None, None] * torch.eye(k, dtype=h.dtype, device=h.device)).to(torch.float32)
    dg = torch.diagonal(h, dim1=1, dim2=2)
    dg = torch.where(dg > 0, dg, torch.ones_like(dg))
    q = values(codes, sc, gs)
    for _ in range(sweeps):
        grad = torch.bmm(w - q, h)
        for i1 in range(0, k, block):
            i2 = min(i1 + block, k)
            gb = grad[:, :, i1:i2].clone()
            moved = torch.zeros_like(gb)
            hb = h[:, i1:i2, i1:i2]
            for i in range(i2 - i1):
                c = i1 + i
                if c % 16 == 0:
                    sd = ue[sc[:, :, c // 16].long()] * gs
                    inv = inverse(sd)
                n = e2m1_round((q[:, :, c] + gb[:, :, i] / dg[:, c][:, None]) * inv)
                v = e2[n.long()] * sd
                d = v - q[:, :, c]
                codes[:, :, c], q[:, :, c], moved[:, :, i] = n, v, d
                gb -= d[:, :, None] * hb[:, None, i]
            if i2 < k:
                grad[:, :, i2:] -= torch.bmm(moved, h[:, i1:i2, i2:])


def pack(codes, sc):
    """codes [.., K], scale codes [.., K / 16] -> block_nvfp4 bytes [.., K / 64, 36]."""
    lead, k = codes.shape[:-1], codes.shape[-1]
    c = codes.reshape(*lead, k // 64, 4, 16)
    q = c[..., :8] | (c[..., 8:] << 4)
    return torch.cat([sc.reshape(*lead, k // 64, 4), q.reshape(*lead, k // 64, 32)], -1)


def unpack(b):
    """block_nvfp4 bytes [.., nb, 36] -> (codes [.., nb x 64], scale codes [.., nb x 4])."""
    lead, nb = b.shape[:-2], b.shape[-2]
    q = b[..., 4:].reshape(*lead, nb, 4, 8)
    return torch.cat([q & 15, q >> 4], -1).reshape(*lead, nb * 64), b[..., :4].reshape(*lead, nb * 4)


def values(codes, sc, gs):
    """Decoded values; gs broadcasts against [E, rows]."""
    ue, e2 = tables(codes.device)
    return e2[codes.long()] * (ue[sc.long()] * gs[:, :, None]).repeat_interleave(16, -1)


# ------------------------------------------------------------------------------------------------- the other types, for comparisons
def dequant(raw, typ, rows, cols):
    """uint8 tensor [E, rows x row bytes] of a ggml type -> float32 [E, rows, cols]."""
    e = raw.shape[0]
    if typ == BF16:
        return raw.reshape(-1).view(torch.bfloat16).reshape(e, rows, cols).float()
    if typ == F32:
        return raw.reshape(-1).view(torch.float32).reshape(e, rows, cols)
    if typ == Q8_0:
        b = raw.reshape(-1, 34)
        d = b[:, :2].reshape(-1).contiguous().view(torch.float16).float()
        return (b[:, 2:].contiguous().view(torch.int8).float() * d[:, None]).reshape(e, rows, cols)
    if typ in (Q4_K, Q5_K):                      # 256 values: scales[12], (high bits[32]), low bits[128], f16 d, f16 dmin
        by = BLOCK[typ][1]
        b = raw.reshape(-1, by)
        # block_q4_K / block_q5_K: d, dmin, scales[12], (qh[32]), qs[128]
        d = b[:, 0:2].contiguous().view(torch.float16).float()
        dm = b[:, 2:4].contiguous().view(torch.float16).float()
        s = b[:, 4:16].to(torch.int32)
        d_, m_, md = s[:, 0:4], s[:, 4:8], s[:, 8:12]
        ls = torch.cat([d_ & 63, (md & 15) | ((d_ >> 2) & 48)], 1).float()
        ms = torch.cat([m_ & 63, (md >> 4) | ((m_ >> 2) & 48)], 1).float()
        if typ == Q4_K:
            q = b[:, 16:].reshape(-1, 4, 32)
            v = torch.cat([q & 15, q >> 4], -1).reshape(-1, 8, 32).float()
        else:
            qh, q = b[:, 16:48], b[:, 48:].reshape(-1, 4, 32)
            hi = torch.stack([(qh >> i) & 1 for i in range(8)], 1)
            v = (torch.cat([q & 15, q >> 4], -1).reshape(-1, 8, 32) | (hi << 4)).float()
        return (v * (d * ls)[:, :, None] - (dm * ms)[:, :, None]).reshape(e, rows, cols)
    die(f"no comparison for ggml type {typ}")


# ---------------------------------------------------------------------------------------------------------------------- statistics
class NoStats:
    kind, has_h = "none", False

    def column_weights(self, layer, role, e0, e1):
        return None


class Imatrix:
    """llama-imatrix GGUF: per expert the sum of squares of its inputs. prior: rows of the layer's mean added to each expert."""
    kind, has_h = "imatrix", False

    def __init__(self, path, prior):
        self.g, self.prior = Gguf(path), prior
        self.last = None

    def column_weights(self, layer, role, e0, e1):
        key = (layer, "down" if role == "down" else "gate")
        if self.last is None or self.last[0] != key:
            n = f"blk.{layer}.ffn_{key[1]}_exps.weight"
            ts, tc = self.g.tensors.get(n + ".in_sum2"), self.g.tensors.get(n + ".counts")
            if ts is None or tc is None:
                die(f"{self.g.path}: no statistics for {n}")
            s = torch.frombuffer(self.g.read(ts), dtype=torch.float32).reshape(ts.ne[1], ts.ne[0]).double()
            c = torch.frombuffer(self.g.read(tc), dtype=torch.float32).double()
            w = (s + self.prior * s.sum(0) / c.sum()) / (c + self.prior)[:, None]
            self.last = (key, (w / w.mean(1, keepdim=True)).float())
        return self.last[1][e0:e1]


class Activations:
    """Recorded expert inputs (fle-kl-aktiv): the exact second moment of each expert's own input, prior rows of the layer's mean added."""
    kind, has_h = "activations", True

    def __init__(self, path, prior, dev, part=None):
        self.path, self.prior, self.dev, self.part = path, prior, dev, part
        self.last = None
        self.tokens = {}

    def load(self, layer, role):
        key = (layer, "d" if role == "down" else "gu")
        if self.last is not None and self.last["key"] == key:
            return self.last
        self.last = None
        pre = f"{self.path}/L{layer:02d}.{key[1]}"
        meta = [[int(x) for x in z.split()] for z in open(pre + ".meta") if z.strip()]
        ne0, ne1, used = meta[0][:3]
        lens = [m[3] for m in meta]
        n = sum(lens)
        have = os.path.getsize(pre + ".x.f16") // (2 * ne0 * ne1)
        if have < n and self.part is None:
            die(f"{pre}.x.f16: {have} rows, the .meta says {n}")
        x = torch.from_file(pre + ".x.f16", size=min(have, n) * ne0 * ne1, dtype=torch.float16).reshape(-1, ne0)
        ids = torch.from_file(pre + ".ids.i32", size=n * used, dtype=torch.int32).reshape(n, used)
        n = min(have, n)
        pick = torch.arange(n)
        if self.part is not None:                # hold out every fourth section (compare)
            sec = torch.repeat_interleave(torch.arange(len(lens)), torch.tensor(lens))[:n]
            pick = pick[(sec % 4 == 3) == (self.part == "eval")]
        flat = ids[pick].reshape(-1).long()
        order = torch.argsort(flat, stable=True)
        n_exp = 256
        cnt = torch.bincount(flat, minlength=n_exp)
        n_exp = len(cnt)
        t, k = pick[order // used], order % used
        rows = t if ne1 == 1 else t * ne1 + k
        start = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(cnt, 0)])
        m = torch.zeros((ne0, ne0), dtype=torch.float64, device=self.dev)
        src = pick if ne1 == 1 else (pick[:, None] * ne1 + torch.arange(ne1)).reshape(-1)
        for a in range(0, len(src), 16384):
            y = x[src[a:a + 16384]].to(self.dev).float()
            m += (y.mT @ y).double()
        self.tokens[key] = (int(cnt.min()), float(cnt.double().median()), int(cnt.max()))
        self.last = {"key": key, "x": x, "rows": rows, "start": start, "cnt": cnt, "mean": m / len(src), "ne0": ne0}
        return self.last

    def second_moment(self, layer, role, e0, e1):
        s = self.load(layer, role)
        h = torch.empty((e1 - e0, s["ne0"], s["ne0"]), dtype=torch.float64, device=self.dev)
        for e in range(e0, e1):
            m = self.prior * s["mean"]
            r = s["rows"][s["start"][e]:s["start"][e + 1]]
            for a in range(0, len(r), 16384):
                y = s["x"][r[a:a + 16384]].to(self.dev).float()
                m = m + (y.mT @ y).double()
            n = len(r) + self.prior
            h[e - e0] = m / n if n > 0 else s["mean"]
        return h

    def column_weights(self, layer, role, e0, e1):
        d = torch.diagonal(self.second_moment(layer, role, e0, e1), dim1=1, dim2=2)
        return (d / d.mean(1, keepdim=True)).float()


class Npz:
    """Basalt's expert statistics: down has each expert's own second moment, gate and up the layer's correlation with each expert's squares."""
    kind = "npz"

    def __init__(self, path, prior, dev):
        import numpy
        self.z, self.prior, self.dev = numpy.load(path), prior, dev
        self.has_h = "cx_0" in self.z

    def _t(self, k):
        return torch.from_numpy(self.z[k]).to(self.dev, torch.float64)

    def second_moment(self, layer, role, e0, e1):
        n = self._t(f"n_{layer}")
        if role == "down" and f"hh_{layer}" in self.z:
            hh = self._t(f"hh_{layer}")
            return (hh[e0:e1] + self.prior * hh.sum(0) / n.sum()) / (n[e0:e1] + self.prior)[:, None, None]
        s, c = ("h2", "ch") if role == "down" else ("x2", "cx")
        c = self._t(f"{c}_{layer}")
        d = torch.sqrt(torch.clamp(torch.diagonal(c), min=1e-30))
        q = torch.sqrt(self._mean(s, layer, n)[e0:e1])
        return q[:, :, None] * (c / d[:, None] / d[None, :])[None] * q[:, None, :]

    def _mean(self, s, layer, n):
        s = self._t(f"{s}_{layer}")
        return (s + self.prior * s.sum(0) / n.sum()) / (n + self.prior)[:, None]

    def column_weights(self, layer, role, e0, e1):
        w = self._mean("h2" if role == "down" else "x2", layer, self._t(f"n_{layer}"))[e0:e1]
        return (w / w.mean(1, keepdim=True)).float()


def open_stats(a, dev, part=None):
    if a.stats:
        return Npz(a.stats, a.prior, dev) if a.stats.endswith(".npz") else Activations(a.stats, a.prior, dev, part)
    return Imatrix(a.imatrix, a.prior) if a.imatrix else NoStats()


# ----------------------------------------------------------------------------------------------------------------------- one group
def load_matrices(g, t, e0, e1, dev):
    rows, cols, ne = t.ne[1], t.ne[0], t.ne[2]
    per = t.nbytes // ne
    raw = torch.frombuffer(g.read(t, e0 * per, (e1 - e0) * per), dtype=torch.uint8).reshape(e1 - e0, per)
    return dequant(raw.to(dev), t.typ, rows, cols)


def round_group(rule, ws, h, cw, a):
    """ws: the matrices that read the same input (gate and up, or down), each [E, rows, K] -> per matrix (codes, scale codes, gs [E])."""
    if rule == "amax":
        return [round_amax(w) + (torch.ones(len(w), device=w.device),) for w in ws]
    gs = [matrix_scale(w, a.headroom) for w in ws]
    w = torch.cat(ws, 1)
    rs = torch.cat([g[:, None].expand(len(w), x.shape[1]) for g, x in zip(gs, ws)], 1)
    if rule == "gptq":
        codes, sc = round_gptq(w, h, rs, a.damp, a.group_order == "energy")
        if a.sweeps:
            descend(w, codes, sc, rs, h, a.damp, a.sweeps)
    else:
        codes, sc = round_rows(w, rs, None if rule == "lsq" else cw)
    out, r = [], 0
    for g, x in zip(gs, ws):
        out.append((codes[:, r:r + x.shape[1]], sc[:, r:r + x.shape[1]], g))
        r += x.shape[1]
    return out


def errors(w, q, cw=None, h=None):
    """Sums over a batch: squared error and energy, plain / weighted by the input's squares / through the input's second moment."""
    d = q - w
    s = {"e": float((d.double() ** 2).sum()), "n": float((w.double() ** 2).sum())}
    if cw is not None:
        c = cw.to(w.device)[:, None, :]
        s["we"], s["wn"] = float((d ** 2 * c).double().sum()), float((w ** 2 * c).double().sum())
    if h is not None:
        hf = h.float()
        s["he"], s["hn"] = float((torch.bmm(d, hf) * d).double().sum()), float((torch.bmm(w, hf) * w).double().sum())
    return s


def add(total, s):
    for k, v in s.items():
        total[k] = total.get(k, 0.0) + v


def rel(s, a="e", b="n"):
    return (s[a] / s[b]) ** 0.5 if s.get(b) else float("nan")


def fmt(s):
    t = f"rms {100 * rel(s):.3f} %"
    if "wn" in s:
        t += f", input-weighted {100 * rel(s, 'we', 'wn'):.3f} %"
    if "hn" in s:
        t += f", output {100 * rel(s, 'he', 'hn'):.3f} %"
    return t


def parse_range(txt, n, what):
    if not txt:
        return list(range(n))
    out = []
    for p in txt.split(","):
        a, _, b = p.partition("-")
        out += range(int(a), int(b or a) + 1)
    if any(x < 0 or x >= n for x in out):
        die(f"{what} {txt}: outside 0-{n - 1}")
    return sorted(set(out))


def trunk_layers(g):
    arch = g.values["general.architecture"]
    return g.values[f"{arch}.block_count"] - (g.values.get(f"{arch}.nextn_predict_layers") or 0)


def top_share(d):
    """The part of a matrix' energy that lies in its strongest direction."""
    d = d.double()
    g = d @ d.T if d.shape[0] <= d.shape[1] else d.T @ d
    t = float(torch.trace(g))
    return float(torch.linalg.eigvalsh(g)[-1]) / t if t > 0 else 0.0


def check_source(rel_g, src, layers, limit, direction_limit, dev):
    """The release must have been quantized from this BF16 file. Quantization leaves an error without a direction; an edit of the weights between
    the two files (an ablation, a merged LoRA) is low rank and shows as one direction that holds much of the difference, even when the
    difference as a whole still looks like quantization."""
    worst, lean = (0.0, ""), (0.0, "")
    for l in sorted({layers[0], layers[len(layers) // 2], layers[-1]}):
        rt, st = expert_tensors(rel_g, l), expert_tensors(src, l)
        for r in ROLES:
            if rt[r].ne != st[r].ne:
                die(f"{rt[r].name}: shapes differ between the two files")
            s, top = {}, 0.0
            for e in (0, rt[r].ne[2] // 2):
                w, q = load_matrices(src, st[r], e, e + 1, dev), load_matrices(rel_g, rt[r], e, e + 1, dev)
                add(s, errors(w, q))
                top = max(top, top_share((q - w)[0]))
            print(f"  source check {rt[r].name}: release ({TYPE_NAME.get(rt[r].typ, rt[r].typ)}) against BF16 {100 * rel(s):.2f} %, "
                  f"{100 * top:.1f} % of it in one direction", flush=True)
            worst, lean = max(worst, (rel(s), rt[r].name)), max(lean, (top, rt[r].name))
    if worst[0] > limit:
        die(f"{worst[1]} of the release differs from the BF16 file by {100 * worst[0]:.1f} % (limit {100 * limit:.1f} %): is this the source it "
            "was made from? (--source-limit)")
    if lean[0] > direction_limit:
        die(f"{lean[1]}: {100 * lean[0]:.0f} % of the difference between the release and the BF16 file lies in one direction (limit "
            f"{100 * direction_limit:.0f} %): the weights were edited between the two, is this the source it was made from? (--direction-limit)")


# --------------------------------------------------------------------------------------------------------------------------- build
def plan_file(rel_g, layers, a):
    """Header bytes and tensor table of the new file."""
    drop = {"general.file_type", "general.name", "fle.nvfp4.rule", "fle.nvfp4.layers", "fle.nvfp4.source"}
    name = a.name or (rel_g.values.get("general.name") or "model") + " fast (NVFP4 experts)"
    kv = [raw for k, raw in rel_g.kv if k not in drop]
    rule = a.rule
    if a.rule != "amax":
        rule += f", matrix scale amax x {a.headroom:g} / (6 x 448)"
    if a.rule == "gptq":
        rule += f", damping {a.damp:g}, prior {a.prior:g}, group order {a.group_order}, {a.sweeps} sweeps"
    kv += [kv_string("general.name", name), kv_u32("general.file_type", FTYPE_NVFP4), kv_string("fle.nvfp4.rule", rule),
           kv_string("fle.nvfp4.layers", ",".join(map(str, layers))), kv_string("fle.nvfp4.source", os.path.basename(a.bf16))]
    todo = {f"blk.{l}.ffn_{r}_exps.weight" for l in layers for r in ROLES}
    out, off = [], 0
    for t in sorted(rel_g.tensors.values(), key=lambda t: t.off):
        items = [Tensor(t.name, t.ne, t.typ, 0)]
        if t.name in todo:
            items = [Tensor(t.name, t.ne, NVFP4, 0), Tensor(t.name[:-len("weight")] + "scale", [t.ne[2]], F32, 0)]
            if items[1].name in rel_g.tensors:
                die(f"{items[1].name} is already in the release file")
        for x in items:
            x.off = off
            off += (x.nbytes + rel_g.align - 1) // rel_g.align * rel_g.align
            out.append(x)
    info = b"".join(struct.pack("<Q", len(t.name.encode())) + t.name.encode() + struct.pack("<I", len(t.ne)) +
                    b"".join(struct.pack("<Q", x) for x in t.ne) + struct.pack("<IQ", t.typ, t.off) for t in out)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(out), len(kv)) + b"".join(kv) + info
    head += b"\0" * (-len(head) % rel_g.align)
    return head, out, len(head) + off


def pwrite_all(fd, data, off):
    mv = memoryview(data)
    while len(mv):
        n = os.pwrite(fd, mv, off)
        mv, off = mv[n:], off + n


def build(a, dev):
    rel_g, src = Gguf(a.release), Gguf(a.bf16)
    for g in (rel_g, src):
        ok, end = g.complete()
        if not ok:
            die(f"{g.path}: {g.size} bytes, the header asks for {end}: truncated copy")
    n_trunk = trunk_layers(rel_g)
    keep = set(parse_range(a.keep_layers, n_trunk, "--keep-layers")) if a.keep_layers else set()
    layers = [l for l in parse_range(a.layers, n_trunk, "--layers") if l not in keep]
    if not layers:
        die("no layer left to convert")
    for l in layers:
        for t in expert_tensors(src, l).values():
            if t.typ != BF16:
                die(f"{t.name}: the source is {TYPE_NAME.get(t.typ, t.typ)}, expected BF16")
    stats = open_stats(a, dev)
    if a.rule == "wlsq" and stats.kind == "none":
        die("--rule wlsq needs --imatrix or --stats")
    if a.rule == "gptq" and not stats.has_h:
        die("--rule gptq needs --stats with second moments")
    if os.path.exists(a.out):
        die(f"{a.out} exists")
    check_source(rel_g, src, layers, a.source_limit, a.direction_limit, dev)
    head, table, total = plan_file(rel_g, layers, a)
    by_name = {t.name: t for t in table}
    base = len(head)
    part, state_path = a.out + ".part", a.out + ".part.json"
    ident = {"release": [os.path.basename(a.release), rel_g.size, rel_g.header_sha], "bf16": [os.path.basename(a.bf16), src.size, src.header_sha],
             "head": hashlib.sha256(head).hexdigest(), "size": total, "rule": a.rule, "stats": stats.kind, "stats_path": a.stats or a.imatrix or "",
             "damp": a.damp, "prior": a.prior, "group_order": a.group_order, "sweeps": a.sweeps, "headroom": a.headroom}
    state = {"ident": ident, "done": [], "report": {}}
    if os.path.exists(state_path) and os.path.exists(part):
        old = json.load(open(state_path))
        if old["ident"] != ident:
            die(f"{part} was started with other options or sources; move it away first")
        state = old
        print(f"continuing {part}: {len(state['done'])} parts are done", flush=True)
    done = set(state["done"])
    fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o644)
    st = os.statvfs(os.path.dirname(os.path.abspath(a.out)))
    if st.f_bavail * st.f_frsize < total - os.fstat(fd).st_blocks * 512 + (2 << 30):
        die(f"not enough space for {total / 1e9:.1f} GB beside {a.out}")
    os.ftruncate(fd, total)
    pwrite_all(fd, head, 0)

    def finish(key):
        os.fsync(fd)
        done.add(key)
        state["done"] = sorted(done)
        tmp = state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f)
        os.replace(tmp, state_path)

    fresh = {f"blk.{l}.ffn_{r}_exps.{s}" for l in layers for r in ROLES for s in ("weight", "scale")}
    t0, n_new = time.time(), 0
    if "copy" not in done:
        n = 0
        for t in table:
            if t.name in fresh:
                continue
            s = rel_g.tensors[t.name]
            for o in range(0, t.nbytes, COPY):
                pwrite_all(fd, rel_g.read(s, o, min(COPY, t.nbytes - o)), base + t.off + o)
            n += t.nbytes
        finish("copy")
        print(f"copied {n / 1e9:.2f} GB in {time.time() - t0:.0f} s", flush=True)
    for i, l in enumerate(layers):
        st_ = expert_tensors(src, l)
        for group, roles in (("gu", ("gate", "up")), ("d", ("down",))):
            key = f"{l}.{group}"
            if key in done:
                continue
            if a.stop_after and n_new >= a.stop_after:
                die(f"stopped after {n_new} groups (--stop-after), {part} waits for the same command")
            n_new += 1
            t1, n_exp = time.time(), st_["gate"].ne[2]
            tot = {r: {} for r in roles}
            scales = {r: [] for r in roles}
            for e0 in range(0, n_exp, a.batch):
                e1 = min(n_exp, e0 + a.batch)
                ws = [load_matrices(src, st_[r], e0, e1, dev) for r in roles]
                h = stats.second_moment(l, roles[0], e0, e1) if stats.has_h else None
                if h is not None:
                    d = torch.diagonal(h, dim1=1, dim2=2)
                    cw = (d / d.mean(1, keepdim=True)).float()
                else:
                    cw = stats.column_weights(l, roles[0], e0, e1)
                    cw = None if cw is None else cw.to(dev)
                for r, w, (codes, sc, gs) in zip(roles, ws, round_group(a.rule, ws, h, cw, a)):
                    q = values(codes, sc, gs[:, None].expand(len(w), w.shape[1]))
                    if not bool(torch.isfinite(q).all()):
                        die(f"blk.{l} {r} experts {e0}-{e1 - 1}: a value is not finite")
                    add(tot[r], errors(w, q, cw, h))
                    b = pack(codes, sc).reshape(-1)
                    buf = bytearray(b.numel())
                    torch.frombuffer(buf, dtype=torch.uint8).copy_(b)
                    t = by_name[f"blk.{l}.ffn_{r}_exps.weight"]
                    pwrite_all(fd, buf, base + t.off + e0 * (t.nbytes // n_exp))
                    scales[r] += gs.cpu().tolist()
                del h
            for r in roles:
                t = by_name[f"blk.{l}.ffn_{r}_exps.scale"]
                pwrite_all(fd, struct.pack(f"<{n_exp}f", *scales[r]), base + t.off)
                state["report"][f"{l}.{r}"] = tot[r]
            finish(key)
            print(f"blk.{l:2d} {group:2s}: " + "; ".join(f"{r} {fmt(tot[r])}" for r in roles) + f"  ({time.time() - t1:.1f} s, "
                  f"{i + 1}/{len(layers)}, {time.time() - t0:.0f} s)", flush=True)
    os.close(fd)
    with open(a.out + ".report.json", "w") as f:
        json.dump({"ident": ident, "layers": layers, "report": state["report"]}, f, indent=1)
    os.replace(part, a.out)
    os.remove(state_path)
    print(f"{a.out}: {total} bytes, {len(table)} tensors, {len(layers)} layers with NVFP4 experts, rule {a.rule}, {time.time() - t0:.0f} s")
    rank(state["report"], layers)


def rank(report, layers):
    """Which layers lose most: the error at the matrices' outputs where the statistics allow it, else the input-weighted one."""
    out = []
    for l in layers:
        s = {}
        for r in ROLES:
            add(s, report.get(f"{l}.{r}", {}))
        k = ("he", "hn") if s.get("hn") else ("we", "wn") if s.get("wn") else ("e", "n")
        out.append((rel(s, *k), l))
    out.sort(reverse=True)
    print("layers by relative error (candidates for --keep-layers; the KL divergence decides): " + ", ".join(f"{l} ({100 * x:.2f} %)" for x, l in out[:10]))


# -------------------------------------------------------------------------------------------------------------------------- verify
def verify(a, dev):
    out = Gguf(a.out)
    rel_g = Gguf(a.release) if a.release else None
    src = Gguf(a.bf16) if a.bf16 else None
    bad = 0

    def fail(msg):
        nonlocal bad
        bad += 1
        print("FAIL " + msg, flush=True)
    ok, end = out.complete()
    if not ok:
        die(f"{a.out}: {out.size} bytes, the header asks for {end}")
    off = 0
    for t in out.tensors.values():               # gguf.cpp wants the data in table order without gaps
        if t.off != off:
            fail(f"{t.name}: offset {t.off}, expected {off}")
        off += (t.nbytes + out.align - 1) // out.align * out.align
    n_trunk = trunk_layers(out)
    nv = [l for l in range(n_trunk) if out.tensors[f"blk.{l}.ffn_gate_exps.weight"].typ == NVFP4]
    for l in range(n_trunk):
        ts = expert_tensors(out, l)
        if len({t.typ == NVFP4 for t in ts.values()}) != 1:
            fail(f"blk.{l}: only some of gate, up, down are NVFP4")
    for t in out.tensors.values():
        m = re.fullmatch(r"blk\.(\d+)\.(ffn_(?:gate|up|down)_exps)\.scale", t.name)
        if m and int(m[1]) >= n_trunk:
            fail(f"{t.name}: a scale in the MTP block; the loader stops with 'wrong number of tensors' when it skips that block")
        if m and (t.typ != F32 or t.ne != [out.tensors[f"blk.{m[1]}.{m[2]}.weight"].ne[2]]):
            fail(f"{t.name}: type {t.typ}, shape {t.ne}")
    print(f"{a.out}: {len(out.tensors)} tensors, NVFP4 experts in {len(nv)} of {n_trunk} layers, name '{out.values.get('general.name')}', "
          f"file type {out.values.get('general.file_type')}, rule '{out.values.get('fle.nvfp4.rule')}'")
    layers = [l for l in parse_range(a.layers, n_trunk, "--layers") if l in nv]
    grand = {"out": {}, "rel": {}, "diff": {}}
    for l in layers:
        ot = expert_tensors(out, l)
        n_exp = ot["gate"].ne[2]
        experts = parse_range(a.experts, n_exp, "--experts")
        for r in ROLES:
            t = ot[r]
            rows, cols = t.ne[1], t.ne[0]
            sct = out.tensors.get(t.name[:-len("weight")] + "scale")
            gs = torch.frombuffer(out.read(sct), dtype=torch.float32) if sct else torch.ones(n_exp)
            if not bool((torch.isfinite(gs) & (gs > 0)).all()):
                fail(f"{t.name}: a matrix scale is not a positive number")
            s = {"out": {}, "rel": {}, "diff": {}}
            per = t.nbytes // n_exp
            for e in experts:
                raw = torch.frombuffer(out.read(t, e * per, per), dtype=torch.uint8).reshape(1, rows, cols // 64, 36).to(dev)
                codes, sc = unpack(raw)
                if int(sc.max()) > 126:
                    fail(f"{t.name} expert {e}: a scale code above 126 (NaN or sign bit)")
                q = values(codes, torch.clamp(sc, max=126), gs[e:e + 1, None].expand(1, rows).to(dev))
                w = load_matrices(src, src.tensors[t.name], e, e + 1, dev) if src else None
                p = load_matrices(rel_g, rel_g.tensors[t.name], e, e + 1, dev) if rel_g else None
                if w is not None:
                    add(s["out"], errors(w, q))
                    if p is not None:
                        add(s["rel"], errors(w, p))
                if p is not None:
                    add(s["diff"], errors(p, q))
            line = f"blk.{l:2d} {r:4s}"
            if src:
                line += f"  NVFP4 / BF16 {100 * rel(s['out']):6.3f} %"
            if src and rel_g:
                line += f"  release ({TYPE_NAME.get(rel_g.tensors[t.name].typ)}) / BF16 {100 * rel(s['rel']):6.3f} %"
            if rel_g:
                line += f"  NVFP4 / release {100 * rel(s['diff']):6.3f} %"
            print(line, flush=True)
            for k in grand:
                add(grand[k], s[k])
            if src and rel(s["out"]) > a.limit:
                fail(f"{t.name}: {100 * rel(s['out']):.1f} % against BF16, limit {100 * a.limit:.1f} %")
    print("all: " + ", ".join(f"{n} {100 * rel(grand[k]):.3f} %" for k, n in
                              (("out", "NVFP4 / BF16"), ("rel", "release / BF16"), ("diff", "NVFP4 / release")) if grand[k]))
    if rel_g and not a.skip_copy_check:
        n = 0
        for t in out.tensors.values():
            if t.name.endswith("_exps.scale") or (t.typ == NVFP4 and rel_g.tensors[t.name].typ != NVFP4):
                continue
            s = rel_g.tensors.get(t.name)
            if s is None or s.typ != t.typ or s.ne != t.ne:
                fail(f"{t.name}: type or shape differs from the release")
                continue
            for o in range(0, t.nbytes, COPY):
                m = min(COPY, t.nbytes - o)
                if out.read(t, o, m) != rel_g.read(s, o, m):
                    fail(f"{t.name}: bytes differ from the release")
                    break
            n += 1
        missing = set(rel_g.tensors) - set(out.tensors)
        if missing:
            fail(f"missing tensors: {sorted(missing)[:5]}")
        new_kv, changed = dict(out.kv), {"general.name", "general.file_type"}
        for k, raw in rel_g.kv:
            if k not in changed and new_kv.get(k) != raw:
                fail(f"metadata {k} differs from the release")
        print(f"{n} other tensors are byte for byte the release's; metadata unchanged except name and file type" if not bad else "see FAIL lines")
    print("verify: " + ("OK" if not bad else f"{bad} failures"))
    sys.exit(1 if bad else 0)


# ------------------------------------------------------------------------------------------------------------------------- compare
def compare(a, dev):
    """The rules side by side on a few experts. With --stats the second moment is fitted on three quarters of the recorded sections and the
    output error measured on the held-out quarter."""
    rel_g, src = Gguf(a.release), Gguf(a.bf16)
    fit, ev = (open_stats(a, dev, "fit"), open_stats(a, dev, "eval")) if a.stats and not a.stats.endswith(".npz") else (open_stats(a, dev), None)
    if ev is not None:
        ev.prior = 0
    im = Imatrix(a.imatrix, a.prior) if a.imatrix else None
    arms = [("amax", {}), ("lsq", {})]
    if im or fit.kind != "none":
        arms.append(("wlsq", {}))
    if fit.has_h:
        for p in a.priors.split(","):
            for d in a.damps.split(","):
                for o in a.orders.split(","):
                    for n in sorted({0, a.sweeps}):
                        arms.append(("gptq", {"damp": float(d), "group_order": o, "prior": float(p), "sweeps": n}))
    n_trunk = trunk_layers(rel_g)
    base = dict(vars(a))
    for l in parse_range(a.layers, n_trunk, "--layers"):
        rt, st = expert_tensors(rel_g, l), expert_tensors(src, l)
        for roles in (("gate", "up"), ("down",)):
            if a.only and a.only not in roles:
                continue
            ex = parse_range(a.experts, rt["gate"].ne[2], "--experts")
            res = {}
            for e in ex:
                ws = [load_matrices(src, st[r], e, e + 1, dev) for r in roles]
                w = torch.cat(ws, 1)
                he = ev.second_moment(l, roles[0], e, e + 1) if ev else None
                cw = im.column_weights(l, roles[0], e, e + 1).to(dev) if im else fit.column_weights(l, roles[0], e, e + 1)
                add(res.setdefault("release", {}), errors(w, torch.cat([load_matrices(rel_g, rt[r], e, e + 1, dev) for r in roles], 1), cw, he))
                hs = {}
                for rule, opt in arms:
                    o = argparse.Namespace(**{**base, **opt})
                    h = None
                    if rule == "gptq":
                        if o.prior not in hs:
                            fit.prior = o.prior
                            hs[o.prior] = fit.second_moment(l, roles[0], e, e + 1)
                        h = hs[o.prior]
                    t1 = time.time()
                    parts = round_group(rule, ws, h, cw, o)
                    q = torch.cat([values(c, s, g[:, None].expand(1, x.shape[1])) for (c, s, g), x in zip(parts, ws)], 1)
                    name = rule + "".join(f" {k} {v}" for k, v in opt.items())
                    add(res.setdefault(name, {}), {**errors(w, q, cw, he), "s": time.time() - t1})
            for name, s in res.items():
                print(f"blk.{l} {'+'.join(roles)}: {name:58s} {fmt(s)}  ({s.get('s', 0) / len(ex):.2f} s an expert)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("build", "verify", "compare"):
        s = sub.add_parser(cmd)
        s.add_argument("--release", required=cmd != "verify", help="finished GGUF: every tensor but the experts comes from here")
        s.add_argument("--bf16", required=cmd != "verify", help="the BF16 GGUF the release was quantized from")
        s.add_argument("--layers", default="", help="e.g. 0-39 or 3,7,11 (default: every trunk layer)")
        s.add_argument("--device", default="cpu", help="cpu (default) or cuda:N")
        s.add_argument("--threads", type=int, default=0, help="CPU threads (default: torch's)")
        if cmd != "build":
            s.add_argument("--experts", default="" if cmd == "verify" else "0-7", help="e.g. 0-7")
        if cmd != "compare":
            s.add_argument("--out", required=True)
        if cmd == "verify":
            s.add_argument("--limit", type=float, default=0.16, help="largest relative RMS error of a tensor against BF16")
            s.add_argument("--skip-copy-check", action="store_true", help="do not compare the other tensors byte for byte")
            continue
        s.add_argument("--imatrix", default="", help="llama-imatrix GGUF")
        s.add_argument("--stats", default="", help="recorded activations (directory) or Basalt's .npz")
        s.add_argument("--prior", type=float, default=256, help="rows of the layer's mean statistics added to each expert's own (Basalt: 16)")
        s.add_argument("--damp", type=float, default=1.0, help="gptq: share of the mean diagonal added to the second moment (Basalt: 0.01)")
        s.add_argument("--group-order", choices=["energy", "none"], default="energy", help="gptq: order of the 16-column groups")
        s.add_argument("--sweeps", type=int, default=2, help="gptq: passes of coordinate descent after it (0: none, as Basalt)")
        s.add_argument("--headroom", type=float, default=1.0, help="how far above amax / 6 the largest group scale may go")
        if cmd == "build":
            s.add_argument("--rule", choices=["amax", "lsq", "wlsq", "gptq"], default="lsq")
            s.add_argument("--keep-layers", default="", help="layers that keep the release's finer experts")
            s.add_argument("--batch", type=int, default=16, help="experts at once")
            s.add_argument("--stop-after", type=int, default=0, help="stop after this many matrix groups (two a layer); the same command goes on")
            s.add_argument("--name", default="", help="general.name of the new file")
            s.add_argument("--source-limit", type=float, default=0.12, help="largest relative RMS difference release / BF16 in the source check")
            s.add_argument("--direction-limit", type=float, default=0.15, help="largest share of that difference in one direction")
        else:
            s.add_argument("--damps", default="1.0,0.5,0.1,0.01")
            s.add_argument("--priors", default="16,256,1024")
            s.add_argument("--orders", default="energy", help="energy,none")
            s.add_argument("--only", choices=["gate", "down"], default="")
    a = p.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    with torch.no_grad():
        {"build": build, "verify": verify, "compare": compare}[a.cmd](a, dev)


if __name__ == "__main__":
    main()
