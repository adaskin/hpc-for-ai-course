"""Week 11: FSDP2 (fully_shard) on CPU processes with gloo: look at what is sharded.

What it shows
  1. before fully_shard every rank holds the whole model; after it each rank holds a 1/N slice
     of every parameter (a DTensor, sharded on dim 0 by default)
  2. the training loop does not change
  3. the result still equals single-process training on the same global batch
Needs a recent PyTorch (torch.distributed.fsdp.fully_shard). On GPUs the same code runs with NCCL.
Run:  python 07_fsdp_demo.py [--world-size 2] [--steps 5]
"""
import argparse

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.fsdp import fully_shard

from dist_utils import launch, make_data, make_model

LR = 0.05


def worker(rank, ws, steps):
    X, y = make_data(32)
    Xr, yr = X[rank::ws], y[rank::ws]

    model = make_model()
    full = sum(p.numel() for p in model.parameters())
    for layer in model:                                      # shard each block, then the root
        if sum(p.numel() for p in layer.parameters()):
            fully_shard(layer)
    fully_shard(model)
    local = sum(p.to_local().numel() for p in model.parameters())
    first = next(model.parameters())
    if rank == 0:
        print(f"parameters: {full}   held by rank 0 after fully_shard: {local}   (about 1/{ws})")
        print(f"first weight: global shape {tuple(first.shape)} -> local shape {tuple(first.to_local().shape)}"
              f"   type {type(first).__name__}\n")

    opt = torch.optim.SGD(model.parameters(), lr=LR)         # built AFTER fully_shard
    for _ in range(steps):
        opt.zero_grad()
        F.mse_loss(model(Xr), yr).backward()                 # all-gather, compute, reduce-scatter inside
        opt.step()
    flat = torch.cat([p.full_tensor().flatten() for p in model.parameters()])   # all ranks call this

    if rank == 0:
        ref = make_model()
        o = torch.optim.SGD(ref.parameters(), lr=LR)
        for _ in range(steps):
            o.zero_grad()
            F.mse_loss(ref(X), y).backward()
            o.step()
        ref_flat = torch.cat([p.detach().flatten() for p in ref.parameters()])
        print(f"after {steps} steps: max |w_fsdp - w_single_process| = {(flat - ref_flat).abs().max().item():.2e}")
    dist.barrier()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--steps", type=int, default=5)
    a = ap.parse_args()
    launch(worker, a.world_size, a.steps)
