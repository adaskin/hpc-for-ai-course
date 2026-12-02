"""Week 11: DDP is "the same training, just split". Checked numerically on CPU (gloo).

Four ways to train the same tiny model for a few SGD steps on the same global batch of 32:
  A  one process, the whole batch                       (the reference)
  B  DDP, 2 ranks, 16 samples each
  C  by hand: backward, then dist.all_reduce on every gradient, divide by N, step
  D  2 ranks, each trains alone on its 16 samples, no communication  (what you get without DDP)
Expected: A == B == C (up to float rounding); the two ranks of D drift apart.
Run:  python 03_ddp_equivalence.py [--world-size 2] [--steps 5]
Real jobs start the same script with:  torchrun --nproc_per_node 2 train.py
"""
import argparse

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from dist_utils import flat_params, launch, make_data, make_model

LR = 0.05


def reference(X, y, steps):
    model = make_model()
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    for _ in range(steps):
        opt.zero_grad()
        F.mse_loss(model(X), y).backward()
        opt.step()
    return flat_params(model)


def worker(rank, ws, steps):
    X, y = make_data(32)
    Xr, yr = X[rank::ws], y[rank::ws]                       # this rank's shard of the global batch

    ddp = DDP(make_model())                                 # construction broadcasts rank 0's weights
    opt = torch.optim.SGD(ddp.parameters(), lr=LR)
    for _ in range(steps):
        opt.zero_grad()
        F.mse_loss(ddp(Xr), yr).backward()                  # hooks all-reduce the gradients here
        opt.step()
    b = flat_params(ddp.module)

    manual = make_model()
    opt = torch.optim.SGD(manual.parameters(), lr=LR)
    for _ in range(steps):
        opt.zero_grad()
        F.mse_loss(manual(Xr), yr).backward()
        for p in manual.parameters():
            dist.all_reduce(p.grad)
            p.grad /= ws
        opt.step()
    c = flat_params(manual)

    alone = make_model()
    opt = torch.optim.SGD(alone.parameters(), lr=LR)
    for _ in range(steps):
        opt.zero_grad()
        F.mse_loss(alone(Xr), yr).backward()
        opt.step()
    d = flat_params(alone)

    gathered = {}
    for name, v in (("ddp", b), ("manual", c), ("alone", d)):
        parts = [torch.empty_like(v) for _ in range(ws)]
        dist.all_gather(parts, v)
        gathered[name] = parts
    if rank == 0:
        a = reference(X, y, steps)
        print(f"{ws} ranks, {steps} steps, global batch 32\n")
        for name in ("ddp", "manual"):
            same = max((p - gathered[name][0]).abs().max().item() for p in gathered[name])
            print(f"{name:7s} max |w - w_single_process| = {(gathered[name][0] - a).abs().max().item():.2e}"
                  f"   max difference between ranks = {same:.2e}")
        drift = max((p - gathered["alone"][0]).abs().max().item() for p in gathered["alone"])
        print(f"alone   max |w - w_single_process| = {(gathered['alone'][0] - a).abs().max().item():.2e}"
              f"   max difference between ranks = {drift:.2e}   <- the replicas have diverged")
        print("\nDDP (and the manual loop) reproduce one big batch because the gradient of a mean is the mean "
              "of the shard gradients (shards of equal size).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--steps", type=int, default=5)
    a = ap.parse_args()
    launch(worker, a.world_size, a.steps)
    
    # the definition of launch() is in dist_utils.py, but here it is for reference:
    # def launch(fn, world_size, *args):
        # mp.spawn(fn, args=(world_size, *args), nprocs=world_size, join=True)
