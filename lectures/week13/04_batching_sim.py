"""Week 13: static batching vs continuous batching for text generation (a simulation, no model).

A GPU serving an LLM runs decode steps. In one step every sequence in the batch gets one new
token. A decode step is memory-bound (the weights are read once per step, whatever the batch),
so we model its time as   step_ms = BASE_MS + PER_SEQ_MS * (sequences in the batch).

  static batching     : take B requests, run until the LONGEST one is done, then the next B
                        (finished sequences leave empty slots that still cost time)
  continuous batching : after every step, finished sequences leave and waiting requests join
                        (the idea behind Orca and vLLM's scheduler)

Prefill is ignored and every request is waiting at time 0. The numbers are illustrative.
Run:  python 04_batching_sim.py [--slots 8] [--requests 64]
"""
import argparse
import random
import statistics

BASE_MS, PER_SEQ_MS = 10.0, 0.25          # illustrative: one step reads all weights (~10 ms)


def lengths(n, seed=0):
    rng = random.Random(seed)
    return [rng.choice([rng.randint(8, 64), rng.randint(64, 512)]) for _ in range(n)]


def static(lens, B):
    t, finish, steps, busy, timeline = 0.0, {}, 0, 0, []
    for s in range(0, len(lens), B):
        group = list(range(s, min(s + B, len(lens))))
        for k in range(max(lens[i] for i in group)):
            active = [i for i in group if k < lens[i]]
            t += BASE_MS + PER_SEQ_MS * len(group)     # empty slots are still in the batch
            steps += 1; busy += len(active)
            timeline.append([i if k < lens[i] else None for i in group] + [None] * (B - len(group)))
            for i in active:
                if k == lens[i] - 1:
                    finish[i] = t
    return t, finish, steps, busy, timeline


def continuous(lens, B):
    t, finish, steps, busy, timeline = 0.0, {}, 0, 0, []
    waiting, slots, left = list(range(len(lens))), [None] * B, {}
    while waiting or any(x is not None for x in slots):
        for j in range(B):                              # fill free slots before the step
            if slots[j] is None and waiting:
                slots[j] = waiting.pop(0); left[slots[j]] = lens[slots[j]]
        active = [i for i in slots if i is not None]
        t += BASE_MS + PER_SEQ_MS * len(active)
        steps += 1; busy += len(active)
        timeline.append(list(slots))
        for j, i in enumerate(slots):
            if i is not None:
                left[i] -= 1
                if left[i] == 0:
                    finish[i] = t; slots[j] = None      # leaves; the slot is free next step
    return t, finish, steps, busy, timeline


def report(name, lens, B, res):
    t, finish, steps, busy, _ = res
    lat = sorted(finish.values())
    p95 = lat[int(0.95 * (len(lat) - 1))]
    print(f"{name:12s} {t / 1e3:8.2f} s {sum(lens) / t * 1e3:9.0f} {busy / (steps * B):10.0%} "
          f"{statistics.mean(lat) / 1e3:9.2f} s {p95 / 1e3:8.2f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--requests", type=int, default=64)
    a = ap.parse_args()
    lens = lengths(a.requests)
    print(f"{a.requests} requests, output lengths {min(lens)}..{max(lens)} tokens "
          f"(mean {statistics.mean(lens):.0f}), batch of {a.slots} slots")
    print(f"step time model: {BASE_MS} ms + {PER_SEQ_MS} ms per sequence in the batch\n")
    print(f"{'scheduler':12s} {'total':>10s} {'tokens/s':>9s} {'slots used':>10s} "
          f"{'mean wait':>11s} {'p95 wait':>10s}")
    report("static", lens, a.slots, static(lens, a.slots))
    report("continuous", lens, a.slots, continuous(lens, a.slots))
    print("\n'wait' = time from the start until the request's last token (all requests arrive at 0)")
