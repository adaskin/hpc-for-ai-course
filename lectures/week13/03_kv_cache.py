"""Week 13: why LLM inference keeps a KV cache, on a tiny decoder written from scratch. CPU only.

Generating token t needs attention over all earlier tokens. Two ways:
  no cache : run the WHOLE sequence (t tokens) through the model at every step -> work grows with t
  KV cache : keep each layer's keys and values; each step runs only the NEW token -> constant work
             per step (apart from reading the cache)
Both must produce exactly the same tokens (greedy decoding). Then: how big the cache gets for
real models (bytes per token = 2 x layers x kv_heads x head_dim x bytes per number).

Run:  python 03_kv_cache.py [--new 480]
"""
import argparse
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.h, self.hd).transpose(1, 2) for t in (q, k, v))  # B,h,T,hd
        if cache is not None:                        # append the new keys/values to the cache
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        # causal attention; with a cache, the T new queries see all cached keys
        a = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab=1000, d=256, heads=4, layers=4, max_len=1024):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab)

    def forward(self, idx, caches=None, start=0):
        x = self.tok(idx) + self.pos(torch.arange(start, start + idx.shape[1]))
        for i, b in enumerate(self.blocks):
            x = b(x, None if caches is None else caches[i])
        return self.head(self.ln(x))


@torch.inference_mode()
def generate_no_cache(model, prompt, new):
    idx, times = prompt, []
    for _ in range(new):
        t0 = time.perf_counter()
        logits = model(idx)[:, -1]                   # recompute everything, keep the last row
        idx = torch.cat([idx, logits.argmax(-1, keepdim=True)], dim=1)
        times.append(time.perf_counter() - t0)
    return idx, times


@torch.inference_mode()
def generate_kv_cache(model, prompt, new):
    caches = [dict() for _ in model.blocks]
    t0 = time.perf_counter()
    logits = model(prompt, caches)[:, -1]            # PREFILL: the whole prompt at once
    prefill = time.perf_counter() - t0
    idx, times = prompt, []
    for _ in range(new):
        nxt = logits.argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
        t0 = time.perf_counter()
        logits = model(nxt, caches, start=idx.shape[1] - 1)[:, -1]   # DECODE: one token
        times.append(time.perf_counter() - t0)
    return idx, times, prefill, caches


def kv_table():
    # (layers, kv_heads, head_dim) from each model's published config.json
    models = [("Qwen2.5-0.5B", 24, 2, 64), ("Llama-3-8B", 32, 8, 128),
              ("Llama-2-7B", 32, 32, 128), ("LLaMA-13B", 40, 40, 128)]
    print("\nKV cache size in fp16/bf16 (2 bytes per number):")
    print(f"   {'model':14s} {'layers':>6s} {'kv heads':>8s} {'head dim':>8s} {'per token':>10s} "
          f"{'2,048 tokens':>12s} {'32 users x 2,048':>17s}")
    for name, L, kvh, hd in models:
        per_tok = 2 * L * kvh * hd * 2                # K and V
        print(f"   {name:14s} {L:6d} {kvh:8d} {hd:8d} {per_tok / 2**10:8.0f} KiB "
              f"{per_tok * 2048 / 2**30:10.2f} GiB {per_tok * 2048 * 32 / 2**30:14.1f} GiB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=int, default=32)
    ap.add_argument("--new", type=int, default=480)
    a = ap.parse_args()
    torch.manual_seed(0)
    model = TinyGPT().eval()
    prompt = torch.randint(0, 1000, (1, a.prompt))
    print(f"tiny decoder: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
          f"prompt {a.prompt} tokens, generate {a.new}, {torch.get_num_threads()} threads\n")

    with torch.inference_mode():
        model(prompt)                                # warm-up (first call is always slow)
    out1, t_no = generate_no_cache(model, prompt, a.new)
    out2, t_kv, prefill, caches = generate_kv_cache(model, prompt, a.new)
    same = torch.equal(out1, out2)
    print(f"same tokens with and without the cache: {same}")
    print(f"total time:  no cache {sum(t_no):6.2f} s    KV cache {prefill + sum(t_kv):6.2f} s "
          f"(prefill {1e3 * prefill:.1f} ms)   -> {sum(t_no) / (prefill + sum(t_kv)):.1f}x faster")
    print("\nms for one new token at sequence length t (median of 16 steps around t):")
    print(f"   {'t':>5s} {'no cache':>9s} {'KV cache':>9s}")

    def around(ts, i):
        return 1e3 * statistics.median(ts[max(0, i - 8):i + 8])

    for step in (8, 96, 224, 352, a.new - 8):
        if step < a.new:
            print(f"   {a.prompt + step:5d} {around(t_no, step):9.2f} {around(t_kv, step):9.2f}")
    kv_bytes = sum(c["k"].numel() + c["v"].numel() for c in caches) * 4
    print(f"\ncache after {out2.shape[1]} tokens: {kv_bytes / 2**20:.2f} MB in fp32 "
          f"({kv_bytes / out2.shape[1] / 1024:.0f} KiB per token = 2 x 4 layers x 256 x 4 bytes)")
    kv_table()


if __name__ == "__main__":
    main()
