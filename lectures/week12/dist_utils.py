"""Week 12 helpers (copied from week11): start N CPU processes that talk through gloo. No GPU needed.

launch(fn, world_size, *args) starts world_size processes. Each one calls
fn(rank, world_size, *args) after init_process_group("gloo", ...) has run.
This is what torchrun does for you with real training scripts (see 03_ddp_equivalence.py).
"""
import os
import socket

os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")   # hides a harmless IPv6 socket warning

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _entry(rank, world_size, port, fn, args):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)                      # one core per process, like one GPU per process
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        fn(rank, world_size, *args)
    finally:
        dist.destroy_process_group()


def launch(fn, world_size, *args):
    mp.spawn(_entry, args=(world_size, free_port(), fn, args), nprocs=world_size, join=True)


def make_model(seed=0, width=64):
    """Small regression MLP. Same seed -> same weights on every rank."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(16, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                         nn.Linear(width, 1))


def make_data(n=64, seed=1):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, 16, generator=g)
    y = X[:, :1] * 2 - X[:, 1:2] + 0.1 * torch.randn(n, 1, generator=g)
    return X, y


def flat_params(model) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in model.parameters()])
