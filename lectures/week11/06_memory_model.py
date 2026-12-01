"""Week 11: why DDP stops working and FSDP starts. Pure arithmetic, no GPU, no processes.

Training state per parameter with fp32 weights and Adam (one number = one 4-byte float):
  weights 4 B + gradients 4 B + Adam moments (m and v) 8 B = 16 B per parameter.
DDP keeps all of it on every GPU. FSDP shards all of it across the N GPUs.
Activations and temporary buffers are NOT counted here: they come on top.
Communication per step, from the collectives (ring cost (N-1)/N * S per collective):
  DDP   one all-reduce of the gradients                2 (N-1)/N * S
  FSDP  all-gather (forward) + all-gather (backward)
        + reduce-scatter (gradients)                   3 (N-1)/N * S
Run:  python 06_memory_model.py [--gpu-gb 15]
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--gpu-gb", type=float, default=15.0, help="usable memory per GPU (T4: about 15)")
a = ap.parse_args()

BYTES_PER_PARAM = 4 + 4 + 8
print(f"fp32 + Adam: {BYTES_PER_PARAM} bytes of training state per parameter; GPU has {a.gpu_gb:.0f} GB\n")
print(f"{'model':>8} {'state':>9} | {'DDP / GPU':>10} | " + " | ".join(f"FSDP N={n}" for n in (2, 4, 8)))
for name, p in (("0.5B", 0.5e9), ("1.5B", 1.5e9), ("7B", 7e9)):
    total = p * BYTES_PER_PARAM / 1e9

    def cell(gb):
        return f"{gb:6.1f} GB " + ("ok " if gb <= a.gpu_gb else "OOM")

    print(f"{name:>8} {total:7.1f} GB | {cell(total):>10} | " + " | ".join(f"{cell(total / n):>10}" for n in (2, 4, 8)))

print("\ncommunication per rank and step, as a multiple of the gradient size S (N GPUs):")
print(f"{'N':>3} {'DDP':>8} {'FSDP':>8} {'FSDP/DDP':>9}")
for n in (2, 4, 8, 64):
    ddp, fsdp = 2 * (n - 1) / n, 3 * (n - 1) / n
    print(f"{n:>3} {ddp:>7.2f}S {fsdp:>7.2f}S {fsdp / ddp:>9.2f}")
print("\nFSDP buys memory with extra communication (the official tutorial: 'increased communication volume').")
