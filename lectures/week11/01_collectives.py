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

    # rank 0: [ 0,  1,  2,  3]
    # rank 1: [10, 11, 12, 13]
    # rank 2: [20, 21, 22, 23]
    # rank 3: [30, 31, 32, 33]
    t = x.clone()
    dist.broadcast(t, src=0)
    # rank 0: [ 0,  1,  2,  3]
    # rank 1: [ 0,  1,  2,  3]
    # rank 2: [ 0,  1,  2,  3]
    # rank 3: [ 0,  1,  2,  3]
    rows["broadcast(src=0)"] = t.tolist()


    t = x.clone()
    dist.reduce(t, dst=0, op=dist.ReduceOp.SUM)
    # rank 0: [60, 64, 68, 72]   (the sum of the four ranks)
    # rank 1-3: undefined (the other ranks don't get the result)
    rows["reduce(dst=0, SUM)"] = t.tolist() if rank == 0 else "(other ranks: not defined)"

    t = x.clone()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    # rank 0-3: [60, 64, 68, 72]   (the sum of the four ranks), 
    # the results are everywhere
    rows["all_reduce(SUM)"] = t.tolist()

    parts = [torch.empty_like(x) for _ in range(ws)]
    dist.all_gather(parts, x)
    # rank 0-3: [ 0,  1,  2,  3, 10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33]
    rows["all_gather"] = torch.cat(parts).tolist()

    out = torch.empty(1)
    dist.reduce_scatter_tensor(out, x, op=dist.ReduceOp.SUM)
    # rank 0: [60]   (slice 0 of the sum of the four ranks)
    # rank 1: [64]   (slice 1 of the sum)
    # rank 2: [68]   (slice 2 of the sum)
    # rank 3: [72]   (slice 3 of the sum)
    # each rank keeps only its own slice of the result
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
