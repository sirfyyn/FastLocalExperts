#!/usr/bin/env python3
"""Checks nvfp4_quant.py on a small made-up model (CPU, under a minute): python tools/nvfp4-quant/test_nvfp4_quant.py
The block layout is compared with gguf-py's NVFP4 decoder (the port of ggml's dequantize_row_nvfp4)."""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "gguf-py"))
sys.path.insert(0, HERE)

import numpy as np
import torch

import gguf
import nvfp4_quant as N
from gguf import GGMLQuantizationType as T

TOOL = os.path.join(HERE, "nvfp4_quant.py")
H, FF, E = 512, 128, 4


def model(path, kind, seed=0, edit=0.0):
    rng = np.random.default_rng(1)
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_name("mini")
    w.add_block_count(3)
    w.add_uint32("qwen4exp.nextn_predict_layers", 1)
    w.add_file_type(7)
    w.add_token_list(["<a>", "Ü", "x" * 300])
    w.add_array("qwen4exp.attention.recurrent_layers", [True, False, True])
    w.add_tensor("token_embd.weight", rng.integers(0, 256, (10, 544), dtype=np.uint8), raw_dtype=T.Q8_0)
    for l in range(3):
        for r, rows, cols in (("down", H, FF), ("gate", FF, H), ("up", FF, H)):
            x = np.random.default_rng([l, len(r), seed]).standard_t(6, (E, rows, cols)).astype(np.float32) * 0.02
            if edit and r == "down":             # a rank-1 change as an ablation makes it, smaller than the quantization limit
                v = np.random.default_rng(9).standard_normal(rows).astype(np.float32)
                x = x + edit * v[None, :, None] * np.random.default_rng(10).standard_normal((E, 1, cols)).astype(np.float32)
            if kind == "bf16":
                raw = torch.from_numpy(x).to(torch.bfloat16).contiguous().view(torch.uint8).numpy().reshape(E, rows, cols * 2)
                w.add_tensor(f"blk.{l}.ffn_{r}_exps.weight", raw, raw_dtype=T.BF16)
            else:
                w.add_tensor(f"blk.{l}.ffn_{r}_exps.weight", gguf.quants.quantize(x, T.Q8_0), raw_dtype=T.Q8_0)
        w.add_tensor(f"blk.{l}.ssm_a", rng.standard_normal(3).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def activations(d):
    rng = np.random.default_rng(7)
    n, used = 1200, 2
    for l in range(2):
        ids = np.stack([rng.permutation(E)[:used] for _ in range(n)]).astype(np.int32)
        for r, ne0, ne1 in (("gu", H, 1), ("d", FF, used)):
            mix = rng.standard_normal((ne0, ne0)) * np.linspace(0.2, 2, ne0)
            x = rng.standard_normal((n * ne1, ne0)) @ mix * 0.05
            x.astype(np.float16).tofile(f"{d}/L{l:02d}.{r}.x.f16")
            ids.tofile(f"{d}/L{l:02d}.{r}.ids.i32")
            open(f"{d}/L{l:02d}.{r}.meta", "w").write("".join(f"{ne0} {ne1} {used} 300\n" for _ in range(4)))


def run(*args, ok=True):
    p = subprocess.run([sys.executable, TOOL, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert (p.returncode == 0) == ok, f"{args}: exit {p.returncode}\n{p.stdout}"
    return p.stdout


def main():
    with tempfile.TemporaryDirectory() as d, torch.no_grad():
        p = {k: os.path.join(d, k + ".gguf") for k in ("rel", "bf", "other", "edited", "lsq", "gptq", "again", "mixed", "bad")}
        model(p["rel"], "q8")
        model(p["bf"], "bf16")
        model(p["other"], "bf16", seed=1)
        model(p["edited"], "bf16", edit=0.001)
        os.mkdir(d + "/akt")
        activations(d + "/akt")
        src = ["--release", p["rel"], "--bf16", p["bf"]]

        # every scale code and every value code decodes as ggml decodes it
        b = torch.randint(0, 256, (1, 64, 8, 36), dtype=torch.uint8)
        b[..., :4] = torch.arange(64 * 8 * 4).reshape(1, 64, 8, 4) % 127
        mine = N.values(*N.unpack(b), torch.ones(1, 64)).numpy().reshape(64, 512)
        assert (mine == gguf.quants.dequantize(b.numpy().reshape(64, 288), T.NVFP4)).all(), "block layout"
        assert (N.pack(*N.unpack(b)) == b).all(), "pack / unpack"

        run("build", *src, "--out", p["lsq"], "--rule", "lsq")
        run("verify", "--out", p["lsq"], *src)
        run("build", *src, "--out", p["gptq"], "--rule", "gptq", "--stats", d + "/akt", "--batch", "3")
        run("verify", "--out", p["gptq"], *src)

        # the file as gguf-py reads it: types, shapes, values x scale near the source, no scale in the MTP block
        t = {x.name: x for x in gguf.GGUFReader(p["gptq"]).tensors}
        s = {x.name: x for x in gguf.GGUFReader(p["bf"]).tensors}
        assert "blk.2.ffn_gate_exps.scale" not in t and t["blk.2.ffn_gate_exps.weight"].tensor_type == T.Q8_0
        for l in range(2):
            for r in N.ROLES:
                n = f"blk.{l}.ffn_{r}_exps."
                assert t[n + "weight"].tensor_type == T.NVFP4 and list(t[n + "scale"].shape) == [E]
                q = gguf.quants.dequantize(t[n + "weight"].data, T.NVFP4) * np.asarray(t[n + "scale"].data)[:, None, None]
                x = gguf.quants.dequantize(s[n + "weight"].data, T.BF16)
                err = np.sqrt(((q - x) ** 2).sum((1, 2)) / (x ** 2).sum((1, 2)))
                assert err.max() < 0.14, (n, err)

        # an interrupted run ends in the same bytes; other options do not continue it
        run("build", *src, "--out", p["again"], "--rule", "gptq", "--stats", d + "/akt", "--batch", "3", "--stop-after", "2", ok=False)
        run("build", *src, "--out", p["again"], "--rule", "lsq", ok=False)
        assert "continuing" in run("build", *src, "--out", p["again"], "--rule", "gptq", "--stats", d + "/akt", "--batch", "3")
        a, b = open(p["again"], "rb").read(), open(p["gptq"], "rb").read()
        assert a == b, "a continued run differs"

        # layers kept in the release's type; a wrong source is refused; a damaged copy is found
        run("build", *src, "--out", p["mixed"], "--rule", "lsq", "--keep-layers", "1")
        assert "in 1 of 2 layers" in run("verify", "--out", p["mixed"], *src)
        assert "is this the source" in run("build", "--release", p["rel"], "--bf16", p["other"], "--out", p["bad"], ok=False)
        assert "in one direction (limit" in run("build", "--release", p["rel"], "--bf16", p["edited"], "--out", p["bad"], ok=False)
        g = N.Gguf(p["lsq"])
        with open(p["lsq"], "r+b") as f:
            f.seek(g.data + g.tensors["blk.1.ssm_a"].off)
            f.write(b"\1")
        assert "bytes differ" in run("verify", "--out", p["lsq"], *src, ok=False)
    print("nvfp4_quant: all checks passed")


if __name__ == "__main__":
    main()
