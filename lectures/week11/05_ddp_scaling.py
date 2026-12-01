"""Week 11: does DDP scale? Weak scaling on CPU processes (gloo), same per-rank batch.

For N = 1, 2, 4 processes (one thread each) we time a training step with DDP:
  full      forward + backward (with the gradient all-reduce) + optimizer step
  compute   the same step inside ddp.no_sync(): no all-reduce, so this is pure compute
exposed communication ~ full - compute. Efficiency = full(1) / full(N): 100 % is perfect.
CPU processes share memory bandwidth and cores, so expect less than 100 %; on real GPUs the
shape is the same but NCCL and NVLink/PCIe set the numbers. Run:
  python 05_ddp_scaling.py [--sizes 1 2 4] [--width 512] [--batch 256]
"""
import argparse
import json
import os
import tempfile
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from dist_utils import launch


def build(width, depth=4):
    torch.manual_seed(0)
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(width, width), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(width, 1))


def timed(step, n, warmup=3):
    for _ in range(warmup):
        step()
    dist.barrier()
    t0 = time.perf_counter()
    for _ in range(n):
        step()
    dist.barrier()
    return (time.perf_counter() - t0) / n * 1000


def worker(rank, ws, width, batch, iters, out):
    ddp = DDP(build(width))
    opt = torch.optim.SGD(ddp.parameters(), lr=1e-3)
    X, y = torch.randn(batch, width), torch.randn(batch, 1)

    def step(sync=True):
        opt.zero_grad()
        if sync:
            F.mse_loss(ddp(X), y).backward()
        else:
            with ddp.no_sync():
                F.mse_loss(ddp(X), y).backward()
        opt.step()

    full = timed(step, iters)
    compute = timed(lambda: step(False), iters)
    if rank == 0:
        json.dump({"full": full, "compute": compute}, open(out, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--iters", type=int, default=20)
    a = ap.parse_args()
    params = sum(p.numel() for p in build(a.width).parameters())
    print(f"model {params / 1e6:.2f}M params ({params * 4 / 1e6:.1f} MB of gradients), per-rank batch {a.batch}, "
          f"{os.cpu_count()} CPU cores\n")
    print(f"{'N':>2} {'full ms':>9} {'compute ms':>11} {'exposed comm ms':>16} {'samples/s':>10} {'efficiency':>11}")
    base = None
    for n in a.sizes:
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "r.json")
            launch(worker, n, a.width, a.batch, a.iters, out)
            r = json.load(open(out))
        base = base or r["full"]
        print(f"{n:>2} {r['full']:>9.1f} {r['compute']:>11.1f} {max(r['full'] - r['compute'], 0):>16.1f} "
              f"{n * a.batch / r['full'] * 1000:>10.0f} {base / r['full'] * 100:>10.0f}%")
