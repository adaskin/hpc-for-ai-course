"""Week 12: the ZeRO memory formulas, with the paper's own example. Pure arithmetic.

Mixed-precision training with Adam (ZeRO paper, Rajbhandari et al.):
  fp16 parameters 2 B + fp16 gradients 2 B + optimizer state K = 12 B
  (fp32 copy of the parameters, Adam momentum, Adam variance: 4 + 4 + 4)   -> 16 B per parameter
Per-GPU model-state memory with N_d data-parallel GPUs and P parameters:
  baseline data parallel (DDP)   (2 + 2 + K) P
  ZeRO-1  shard optimizer state   2P + 2P + K P / N_d
  ZeRO-2  + shard gradients       2P + (2 + K) P / N_d
  ZeRO-3  + shard parameters      (2 + 2 + K) P / N_d          (the same idea as FSDP, Week 11)
Activations and temporary buffers come on top.
Run:  python 04_zero_memory.py [--params 7.5e9] [--gpus 64]
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--params", type=float, default=7.5e9)
ap.add_argument("--gpus", type=int, default=64)
ap.add_argument("--gpu-gb", type=float, default=32.0, help="memory per GPU, for the 'fits?' column")
a = ap.parse_args()
P, N, K = a.params, a.gpus, 12

rows = [("DDP (no ZeRO)", (2 + 2 + K) * P),
        ("ZeRO-1: optimizer state", 2 * P + 2 * P + K * P / N),
        ("ZeRO-2: + gradients", 2 * P + (2 + K) * P / N),
        ("ZeRO-3: + parameters", (2 + 2 + K) * P / N)]
print(f"P = {P / 1e9:g}B parameters, N_d = {N} GPUs, K = {K}\n")
print(f"{'':26s} {'GB per GPU':>11s}  fits in {a.gpu_gb:g} GB?")
for name, b in rows:
    print(f"{name:26s} {b / 1e9:11.1f}  {'yes' if b / 1e9 <= a.gpu_gb else 'no'}")
print("\nThe paper's Figure 1 uses this case (7.5B, 64 GPUs): 120, 31.4, 16.6 and 1.9 GB.")
print("Communication: ZeRO-1 and ZeRO-2 send what DDP sends; ZeRO-3 adds about 50 % (all-gather of the")
print("parameters in forward and backward), like FSDP in Week 11.")
