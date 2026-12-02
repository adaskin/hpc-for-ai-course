"""Week 11: a complete DDP training script that runs on CPU (gloo) or GPU (nccl).

    torchrun --nproc_per_node 2 train.py     # 2 processes
    python train.py                          # 1 process, no torchrun needed

Everything the distributed run needs comes from torchrun's environment variables
(RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT). If they are missing we
fill in world-size-1 defaults, so the same file runs standalone.
"""
import datetime
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler


# ---------------------------------------------------------------- data / model
class SyntheticDataset(Dataset):
    """1024 samples, 32 features, 10 classes.

    Deterministic on purpose: every rank builds the SAME arrays, and
    DistributedSampler gives each rank a different slice of *indices*.
    """

    def __init__(self, n=1024, d=32, classes=10, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, d, generator=g)
        self.y = torch.randint(0, classes, (n,), generator=g)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], int(self.y[i])


def make_model(d=32, classes=10):
    return nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, classes))


# -------------------------------------------------------------------- helpers
def default_env():
    """torchrun sets these. Without it (`python train.py`) we use world size 1."""
    for k, v in (("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "1"),
                 ("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", "29500")):
        os.environ.setdefault(k, v)


def pick_device():
    if torch.cuda.is_available():
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)          # pin this process to its GPU
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


# ---------------------------------------------------------------------- main
def main():
    default_env()
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    has_cuda = torch.cuda.is_available()
    backend = "nccl" if has_cuda else "gloo"       # <-- the fix

    dist.init_process_group(backend=backend,
                            timeout=datetime.timedelta(minutes=30))
    device = pick_device()

    torch.manual_seed(0)                           # identical init everywhere ...
    model = make_model().to(device)
    model = DDP(model, device_ids=[device.index] if has_cuda else None)

    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()

    ds = SyntheticDataset()
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank)
    loader = DataLoader(ds, batch_size=32, sampler=sampler, num_workers=0)

    if rank == 0:
        print(f"backend={backend}  world_size={world_size}  device={device}")
        print(f"dataset={len(ds)}  per-rank samples={len(sampler)}  "
              f"global batch={32 * world_size}")

    epochs = 5
    for epoch in range(epochs):
        sampler.set_epoch(epoch)                   # REQUIRED: reshuffle each epoch
        model.train()
        running = torch.zeros((), device=device)   # accumulate on device (Week 10)
        data_wait = step_time = 0.0
        steps = 0
        t_epoch = time.perf_counter()

        for x, y in loader:
            t0 = time.perf_counter()
            x, y = x.to(device), y.to(device)
            t1 = time.perf_counter()

            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()                        # all-reduce happens here
            opt.step()

            running += loss.detach()               # no .item() in the loop
            steps += 1
            data_wait += t1 - t0
            step_time += time.perf_counter() - t1

        if rank == 0:                              # .item() once per epoch
            print(f"epoch {epoch}  loss={running.item() / steps:.4f}  "
                  f"steps={steps}  data_wait={data_wait:.2f}s  "
                  f"step={step_time:.2f}s  "
                  f"total={time.perf_counter() - t_epoch:.2f}s")

    if rank == 0:                                  # save once
        torch.save(model.module.state_dict(), "ddp_checkpoint.pt")
    dist.barrier()                                 # others wait for the file
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

# run it
# torchrun --nproc_per_node 2 train.py     # 2 CPU processes
# torchrun --nproc_per_node 4 train.py     # 4 (needs ~4 free cores to be useful)
# python train.py                          # single process, no torchrun