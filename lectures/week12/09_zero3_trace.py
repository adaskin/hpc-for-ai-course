"""Week 12: record a profiler trace of a ZeRO-3-style run (FSDP2 = PyTorch's ZeRO-3), CPU + gloo.

FSDP2's fully_shard shards parameters, gradients and optimizer states, which is ZeRO stage 3.
Each step a rank all-gathers a layer's parameters just before using it, and reduce-scatters its
gradients after backward. This script records 3 steps with torch.profiler on 2 processes and
  * prints the time spent in the collectives on rank 0
  * writes trace_rank0.json / trace_rank1.json: open them at https://ui.perfetto.dev
    (or chrome://tracing) and look for the all_gather / reduce_scatter blocks between the matmuls

On real GPUs the same code (backend nccl) shows the communication on its own CUDA stream,
overlapping with compute. This is the "pre-recorded trace" of the lab when no multi-GPU machine is available.
Run:  python 09_zero3_trace.py [--width 512]
"""
import argparse

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import fully_shard
from torch.profiler import ProfilerActivity, profile, record_function

from dist_utils import launch


def worker(rank, ws, width):
    torch.manual_seed(0)
    model = nn.Sequential(*[nn.Sequential(nn.Linear(width, width), nn.ReLU()) for _ in range(4)],
                          nn.Linear(width, 1))
    for block in model:
        fully_shard(block)                  # each block: its own all-gather / reduce-scatter
    fully_shard(model)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(rank)
    x, y = torch.randn(64, width, generator=g), torch.randn(64, 1, generator=g)

    F.mse_loss(model(x), y).backward(); opt.step(); opt.zero_grad()      # warm-up step
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for step in range(3):
            with record_function(f"step {step}"):
                loss = F.mse_loss(model(x), y)
                loss.backward()
                opt.step()
                opt.zero_grad()
    prof.export_chrome_trace(f"trace_rank{rank}.json")

    if rank == 0:
        rows = []
        for e in prof.key_averages():
            name = e.key.lower()
            if any(k in name for k in ("all_gather", "reduce_scatter", "allgather", "reducescatter",
                                        "aten::addmm", "aten::mm", "optimizer.step", "adam")):
                rows.append((e.key, e.count, e.cpu_time_total / 1e3))
        print(f"rank 0, 3 steps, width {width}: selected events (CPU time, ms)")
        for name, n, ms in sorted(rows, key=lambda r: -r[2])[:12]:
            print(f"  {name[:60]:60s} x{n:<4d} {ms:8.2f}")
        print("\nwrote trace_rank0.json and trace_rank1.json: open them at https://ui.perfetto.dev")
    dist.barrier()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=512)
    a = ap.parse_args()
    launch(worker, 2, a.width)
