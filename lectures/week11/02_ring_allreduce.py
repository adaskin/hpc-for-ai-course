"""Week 11: ring all-reduce written by hand with send/recv, checked against dist.all_reduce.

Phase 1 (reduce-scatter): N-1 steps; each rank passes one chunk to its right neighbour and adds
                          the chunk it receives from its left. Afterwards each rank owns one
                          fully summed chunk.
Phase 2 (all-gather):     N-1 steps; the summed chunks travel around the ring.
Each rank sends 2 (N-1) chunks of size S/N, i.e. 2 (N-1)/N * S bytes, whatever N is.
Run:  python 02_ring_allreduce.py [--world-size 4] [--numel 1200000]
"""
import argparse

import torch
import torch.distributed as dist

from dist_utils import launch


def ring_all_reduce(x: torch.Tensor, rank: int, ws: int):
    chunks = list(x.clone().chunk(ws))
    left, right = (rank - 1) % ws, (rank + 1) % ws
    sent = 0
    for step in range(ws - 1):                                   # phase 1: reduce-scatter
        send_i, recv_i = (rank - step) % ws, (rank - step - 1) % ws
        buf = torch.empty_like(chunks[recv_i])
        reqs = [dist.isend(chunks[send_i], right), dist.irecv(buf, left)]
        for r in reqs:
            r.wait()
        chunks[recv_i] += buf
        sent += chunks[send_i].numel() * 4
    for step in range(ws - 1):                                   # phase 2: all-gather
        send_i, recv_i = (rank + 1 - step) % ws, (rank - step) % ws
        buf = torch.empty_like(chunks[recv_i])
        reqs = [dist.isend(chunks[send_i], right), dist.irecv(buf, left)]
        for r in reqs:
            r.wait()
        chunks[recv_i].copy_(buf)
        sent += chunks[send_i].numel() * 4
    return torch.cat(chunks), sent


def worker(rank, ws, numel):
    numel -= numel % ws                                          # equal chunks, to keep the code short
    torch.manual_seed(rank)
    x = torch.randn(numel)
    mine, sent = ring_all_reduce(x, rank, ws)
    ref = x.clone()
    dist.all_reduce(ref)
    err = (mine - ref).abs().max().item()
    model = 2 * (ws - 1) / ws * numel * 4
    if rank == 0:
        print(f"world size {ws}, tensor {numel * 4 / 1e6:.1f} MB")
        print(f"max |ring - dist.all_reduce| = {err:.2e}")
        print(f"bytes sent per rank: {sent / 1e6:.2f} MB   model 2(N-1)/N * S = {model / 1e6:.2f} MB")
        for n in (2, 4, 8, 64):
            print(f"  N = {n:2d}: 2(N-1)/N = {2 * (n - 1) / n:.2f} x S per rank")
        print("The cost per rank barely grows with N: that is why all-reduce scales.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-size", type=int, default=4)
    ap.add_argument("--numel", type=int, default=1_200_000)
    a = ap.parse_args()
    launch(worker, a.world_size, a.numel)
