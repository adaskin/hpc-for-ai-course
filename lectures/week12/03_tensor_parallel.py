"""Week 12: Megatron-style tensor parallelism of an MLP, by hand, on CPU processes (gloo).

    y = relu(x @ W1) @ W2        W1: d x h,  W2: h x d

Column-parallel W1: rank r keeps columns  W1[:, r*h/N:(r+1)*h/N]  -> its own slice of the hidden layer
Row-parallel    W2: rank r keeps rows     W2[r*h/N:(r+1)*h/N, :]  -> a partial sum of y
One all-reduce (sum) of the partial outputs gives the full y on every rank.
relu works on each slice separately, so no communication is needed in between.
Run:  python 03_tensor_parallel.py [--world-size 2] [--d 256] [--hidden 1024]
"""
import argparse

import torch
import torch.distributed as dist

from dist_utils import launch


def worker(rank, ws, d, hidden, tokens):
    torch.manual_seed(0)                                   # same full weights on every rank
    W1, W2 = torch.randn(d, hidden) / d ** 0.5, torch.randn(hidden, d) / hidden ** 0.5
    x = torch.randn(tokens, d)
    k = hidden // ws
    W1_mine = W1[:, rank * k:(rank + 1) * k]               # column shard
    W2_mine = W2[rank * k:(rank + 1) * k, :]               # row shard

    h_mine = torch.relu(x @ W1_mine)                       # tokens x k   (no communication)
    y_partial = h_mine @ W2_mine                           # tokens x d   (a partial sum)
    y = y_partial.clone()
    dist.all_reduce(y)                                     # the ONE all-reduce of the MLP

    ref = torch.relu(x @ W1) @ W2                          # one process, full weights
    if rank == 0:
        full = W1.numel() + W2.numel()
        print(f"{ws} ranks, d = {d}, hidden = {hidden}, {tokens} tokens")
        print(f"weights per rank: {W1_mine.numel() + W2_mine.numel():,} of {full:,} (1/{ws})")
        print(f"max |y_tensor_parallel - y_single| = {(y - ref).abs().max().item():.1e}")
        print(f"all-reduce per MLP forward: tokens x d = {tokens * d * 4 / 1e3:.0f} KB of activations")
        print("Every layer (and its backward) needs such an all-reduce: that is why TP stays inside one")
        print("machine with a fast link (NVLink), while FSDP / data parallelism goes across machines.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--tokens", type=int, default=8)
    a = ap.parse_args()
    launch(worker, a.world_size, a.d, a.hidden, a.tokens)
