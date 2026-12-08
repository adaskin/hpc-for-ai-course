"""Week 12: the pipeline bubble, drawn and counted. Pure arithmetic, no processes.

A model is cut into S stages (one per GPU). A batch is cut into M micro-batches.
GPipe schedule (fill-drain): all forwards, then all backwards.
Assumption: a backward takes 2x a forward (a common rule of thumb), every stage takes the same time.
Bubble fraction (idle share of each GPU) = (S - 1) / (M + S - 1).
Run:  python 01_pipeline_schedule.py [--stages 4] [--micro 1 4 8]
"""
import argparse


def gpipe_timeline(S, M):
    """Return one string per stage; F = forward, B = backward (2 slots), . = idle."""
    T_f = M + S - 1                                   # forward phase length (in forward units)
    rows = []
    for s in range(S):
        f = ["."] * T_f
        for m in range(M):
            f[s + m] = str(m)                         # stage s runs micro-batch m at time s + m
        b = ["."] * T_f
        for m in range(M):
            b[(S - 1 - s) + (M - 1 - m)] = str(m)     # backward runs the other way
        back = "".join(c * 2 if c != "." else ".." for c in b)
        rows.append("".join(f) + " | " + back)
    return rows


ap = argparse.ArgumentParser()
ap.add_argument("--stages", type=int, default=4)
ap.add_argument("--micro", type=int, nargs="+", default=[1, 4, 8])
a = ap.parse_args()
S = a.stages
for M in a.micro:
    print(f"S = {S} stages, M = {M} micro-batches   (digits = micro-batch id, . = idle)")
    print("          forward" + " " * max(0, M + S - 8) + " | backward (2 units each)")
    for s, row in enumerate(gpipe_timeline(S, M)):
        print(f"  GPU {s}:  {row}")
    print(f"  bubble = (S-1)/(M+S-1) = {S - 1}/{M + S - 1} = {(S - 1) / (M + S - 1):.0%} idle\n")

print(f"bubble fraction for S = {S} stages:")
for M in (1, 2, 4, 8, 16, 32, 64):
    print(f"  M = {M:2d}: {(S - 1) / (M + S - 1):5.1%}")
print("More micro-batches -> smaller bubble, but each micro-batch is smaller (less efficient kernels),")
print("and GPipe keeps the activations of all M micro-batches until their backward runs.")
