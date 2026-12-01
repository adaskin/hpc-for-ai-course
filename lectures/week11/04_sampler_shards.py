"""Week 11: what DistributedSampler hands to each rank. No process group is needed
(we pass num_replicas and rank by hand). Run:  python 04_sampler_shards.py
"""
import torch
from torch.utils.data import DistributedSampler

data = list(range(10))          # a dataset of 10 samples; any object with __len__ works
WS = 4


def shards(**kw):
    return [list(DistributedSampler(data, num_replicas=WS, rank=r, **kw)) for r in range(WS)]


print(f"10 samples, {WS} ranks")
print("\nshuffle=False, drop_last=False (default): the sampler pads by repeating indices")
for r, s in enumerate(shards(shuffle=False)):
    print(f"  rank {r}: {s}")
print("\nshuffle=False, drop_last=True: the tail is dropped, every rank gets the same count")
for r, s in enumerate(shards(shuffle=False, drop_last=True)):
    print(f"  rank {r}: {s}")

print("\nshuffle=True: the order depends on seed + epoch, so call set_epoch(epoch) every epoch")
samplers = [DistributedSampler(data, num_replicas=WS, rank=r, shuffle=True, seed=0) for r in range(WS)]
for epoch in (0, 0, 1):
    for s in samplers:
        s.set_epoch(epoch)
    print(f"  set_epoch({epoch}): rank 0 -> {list(samplers[0])}   rank 1 -> {list(samplers[1])}")
union = sorted(i for s in samplers for i in s)
print(f"\nall ranks together cover the data (with padding duplicates): {union}")
print("Without set_epoch every epoch repeats the same order (see the docs warning).")
