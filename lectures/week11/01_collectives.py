"""Week 11: the collectives, on 4 CPU processes (gloo).

Every rank starts with a small tensor. We run each collective and print what every
rank holds afterwards. Run:  python 01_collectives.py [--world-size 4]
"""
import argparse

import torch
import torch.distributed as dist

from dist_utils import launch


def worker(rank, ws):
    x = torch.arange(ws, dtype=torch.float32) + 10 * rank        # rank r holds [10r, 10r+1, ...]
    rows = {"start": x.tolist()}

    t = x.clone()
    dist.broadcast(t, src=0)
    rows["broadcast(src=0)"] = t.tolist()

    t = x.clone()
    dist.reduce(t, dst=0, op=dist.ReduceOp.SUM)
    rows["reduce(dst=0, SUM)"] = t.tolist() if rank == 0 else "(other ranks: not defined)"

    t = x.clone()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    rows["all_reduce(SUM)"] = t.tolist()

    parts = [torch.empty_like(x) for _ in range(ws)]
    dist.all_gather(parts, x)
    rows["all_gather"] = torch.cat(parts).tolist()

    out = torch.empty(1)
    dist.reduce_scatter_tensor(out, x, op=dist.ReduceOp.SUM)
    rows["reduce_scatter(SUM)"] = out.tolist()

    everything = [None] * ws
    dist.all_gather_object(everything, rows)                     # only to print neatly on rank 0
    if rank == 0:
        for name in rows:
            print(f"{name:22s}", "   ".join(f"r{r}: {everything[r][name]}" for r in range(ws)))
        print("\nall_reduce = reduce_scatter + all_gather (the ring algorithm does exactly this).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-size", type=int, default=4)
    launch(worker, ap.parse_args().world_size)
