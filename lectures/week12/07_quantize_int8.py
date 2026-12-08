"""Week 12: post-training INT8 quantization, first by hand, then with torchao. CPU only.

1. the formula on four numbers:  q = round(x / scale) + zero_point,  x_hat = (q - zero_point) * scale
2. one outlier ruins per-tensor scaling; per-channel scaling (one scale per output row) fixes it
3. torchao on a trained MLP: fp32 vs int8 weight-only vs int8 dynamic (weights and activations)
   -> file size, accuracy, max output difference, CPU latency

torchao is PyTorch's current quantization library (torch.ao.quantization is deprecated).
Run:  pip install torchao      then   python 07_quantize_int8.py   (add --compile to also time
      the torch.compile versions; that is where the int8 kernels get fused)
"""
import argparse
import io
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize(x, scale, zero_point=0, qmin=-127, qmax=127):
    return torch.clamp(torch.round(x / scale) + zero_point, qmin, qmax)


def dequantize(q, scale, zero_point=0):
    return (q - zero_point) * scale


def by_hand():
    print("1) symmetric INT8 on four numbers")
    x = torch.tensor([-1.0, 0.0, 0.5, 2.54])
    scale = x.abs().max() / 127                       # the largest value maps to 127
    q = quantize(x, scale)
    print(f"   x       = {[round(v, 2) for v in x.tolist()]}")
    print(f"   scale   = max|x| / 127 = {x.abs().max().item():.2f} / 127 = {scale.item():.4f}")
    print(f"   q       = round(x / scale) = {q.int().tolist()}   (stored as int8: 1 byte each)")
    print(f"   x_hat   = q * scale = {[round(v, 4) for v in dequantize(q, scale).tolist()]}")

    print("\n   asymmetric (uint8 0..255): scale = (max - min) / 255, zero_point = round(-min / scale)")
    for name, a in [("ReLU outputs in [0, 6]", torch.tensor([0.0, 0.7, 3.0, 6.0])),
                    ("GELU outputs in [-0.17, 6]", torch.tensor([-0.17, 0.0, 1.0, 6.0]))]:
        s = (a.max() - a.min()) / 255
        zp = int(torch.round(-a.min() / s))           # the integer that stands for 0.0
        qa = quantize(a, s, zp, 0, 255)
        print(f"   {name}: scale = {s.item():.4f}, zero_point = {zp}, q = {qa.int().tolist()}, "
              f"x_hat = {[round(v, 3) for v in dequantize(qa, s, zp).tolist()]}")

    print("\n2) per-tensor vs per-channel scales, weight matrix 256 x 256 with one outlier row")
    torch.manual_seed(0)
    W = 0.02 * torch.randn(256, 256)
    W[7] *= 50                                         # one output channel with large weights
    s_t = W.abs().max() / 127                          # one scale for the whole tensor
    err_t = (dequantize(quantize(W, s_t), s_t) - W)
    s_c = W.abs().amax(dim=1, keepdim=True) / 127      # one scale per output row
    err_c = (dequantize(quantize(W, s_c), s_c) - W)
    normal = torch.ones(256, dtype=torch.bool); normal[7] = False
    zero_t = (quantize(W[normal], s_t) == 0).float().mean().item()
    print(f"   per-tensor : 1 scale = {s_t.item():.5f}; normal rows: mean |error| = "
          f"{err_t[normal].abs().mean().item():.2e}, {zero_t:.0%} of their weights round to 0")
    print(f"   per-channel: 256 scales (~{s_c[normal].mean().item():.5f} for normal rows); "
          f"mean |error| = {err_c[normal].abs().mean().item():.2e}")
    print(f"   -> per-channel is {err_t[normal].abs().mean() / err_c[normal].abs().mean():.0f}x "
          f"more accurate here, for 256 extra floats")


def make_task(n, d=256, classes=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(classes, d, generator=torch.Generator().manual_seed(42))
    y = torch.randint(0, classes, (n,), generator=g)
    return centers[y] + 6.0 * torch.randn(n, d, generator=g), y


def mlp(d=256, h=1024, classes=10):
    return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(),
                         nn.Linear(h, h), nn.ReLU(), nn.Linear(h, classes))


def size_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 2**20


def latency_ms(model, x, reps=50):
    with torch.inference_mode():
        for _ in range(5):
            model(x)
        t0 = time.perf_counter()
        for _ in range(reps):
            model(x)
    return 1e3 * (time.perf_counter() - t0) / reps


def with_torchao(compile_too):
    import copy
    import warnings
    warnings.filterwarnings("ignore")
    from torchao.quantization import (Int8DynamicActivationInt8WeightConfig, Int8WeightOnlyConfig,
                                      quantize_)

    print("\n3) torchao on a trained MLP (256 -> 1024 -> 1024 -> 1024 -> 10)")
    torch.manual_seed(0)
    model = mlp()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x, y = make_task(20_000)
    for i in range(0, 20_000, 200):                   # one quick epoch in fp32
        loss = F.cross_entropy(model(x[i:i + 200]), y[i:i + 200])
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    xt, yt = make_task(5000, seed=1)
    x1, x256 = xt[:1], xt[:256]
    with torch.inference_mode():
        ref = model(xt)

    variants = {"fp32": model}
    for name, cfg in [("int8 weight-only", Int8WeightOnlyConfig()),
                      ("int8 dynamic (W8A8)", Int8DynamicActivationInt8WeightConfig())]:
        m = copy.deepcopy(model)
        quantize_(m, cfg)                              # replaces each Linear weight in place
        variants[name] = m
    print(f"   layer 0 weight after int8 weight-only: {type(variants['int8 weight-only'][0].weight).__name__}")

    print(f"\n   {'model':20s} {'size MiB':>8s} {'accuracy':>9s} {'max |diff|':>11s} "
          f"{'ms @ batch 1':>13s} {'ms @ batch 256':>15s}")
    for name, m in variants.items():
        with torch.inference_mode():
            out = m(xt)
        acc = (out.argmax(1) == yt).float().mean().item()
        print(f"   {name:20s} {size_mb(m):8.2f} {acc:9.2%} {(out - ref).abs().max().item():11.4f} "
              f"{latency_ms(m, x1):13.3f} {latency_ms(m, x256):15.3f}")
        if compile_too:
            mc = torch.compile(m)
            print(f"   {'  + torch.compile':20s} {'':8s} {'':9s} {'':11s} "
                  f"{latency_ms(mc, x1):13.3f} {latency_ms(mc, x256):15.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--compile", action="store_true", help="also time torch.compile versions")
    a = p.parse_args()
    print(f"torch {torch.__version__}, {torch.get_num_threads()} CPU threads\n")
    by_hand()
    try:
        with_torchao(a.compile)
    except ImportError:
        print("\n3) skipped: pip install torchao")
