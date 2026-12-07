"""Week 12: a real 2-stage pipeline with PyTorch's torch.distributed.pipelining, on CPU (gloo).

Stage 0 (rank 0) holds the first half of the model, stage 1 (rank 1) the second half.
ScheduleGPipe splits the batch into micro-batches and sends activations forward and
gradients backward between the ranks. We check the gradients against one process.
Run:  python 02_pipeline_gloo.py [--micro 4]
"""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe

from dist_utils import launch


def full_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))


def loss_fn(out, y):
    return F.mse_loss(out, y)


def worker(rank, ws, micro):
    model = full_model()
    halves = [model[:2], model[2:]]                       # stage 0: layers 0-1, stage 1: layers 2-4
    stage = PipelineStage(halves[rank], stage_index=rank, num_stages=ws, device=torch.device("cpu"))
    schedule = ScheduleGPipe(stage, n_microbatches=micro, loss_fn=loss_fn)

    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(32, 16, generator=g), torch.randn(32, 1, generator=g)
    if rank == 0:
        schedule.step(x)                                  # first stage feeds the input
    else:
        losses = []
        schedule.step(target=y, losses=losses)            # last stage computes the loss
        print(f"rank 1: {micro} micro-batch losses: {[round(l.item(), 3) for l in losses]}")

    mine = torch.cat([p.grad.flatten() for p in halves[rank].parameters()])
    ref = full_model()
    F.mse_loss(ref(x), y).backward()                      # the same batch, one process
    ref_half = ref[:2] if rank == 0 else ref[2:]
    theirs = torch.cat([p.grad.flatten() for p in ref_half.parameters()])
    print(f"rank {rank}: holds {sum(p.numel() for p in halves[rank].parameters())} parameters; "
          f"max |grad_pipeline - grad_single| = {(mine - theirs).abs().max().item():.1e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--micro", type=int, default=4)
    launch(worker, 2, ap.parse_args().micro)
