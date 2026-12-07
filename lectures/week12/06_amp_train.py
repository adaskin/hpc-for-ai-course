"""Week 12 lab: train the same small CNN in fp32 and in mixed precision, then compare.

The training loop is the official PyTorch AMP recipe ("Automatic Mixed Precision"):
    with torch.autocast(device_type=..., dtype=...):   # forward + loss in low precision
        loss = loss_fn(model(x), y)
    scaler.scale(loss).backward()                      # GradScaler: only needed for fp16
    scaler.step(opt); scaler.update(); opt.zero_grad()

What is measured, for each mode:
  * time per step (median over the timed steps; the first steps are warm-up)
  * activation memory: bytes autograd saves for backward (counted with saved_tensors_hooks,
    so it works on CPU and GPU alike); on a GPU also torch.cuda.max_memory_allocated
  * the loss curve and the final test accuracy

Data: synthetic 3x32x32 images, 10 classes, each class = a fixed random pattern + noise
(learnable in a few hundred steps, no download). Swap in CIFAR-10 for the real thing.

Run:  python 06_amp_train.py                    # fp32 vs bf16 on CPU, fp32 vs fp16 on a GPU
      python 06_amp_train.py --modes fp32 bf16 --steps 300 --plot amp_loss.png
On a Colab T4 use fp16 (the T4 has no fast bf16): python 06_amp_train.py --modes fp32 fp16
"""
import argparse
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

DTYPES = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def make_cnn(width=64, classes=10):
    return nn.Sequential(
        nn.Conv2d(3, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
        nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(),
        nn.Conv2d(2 * width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(2 * width * 8 * 8, 256), nn.ReLU(), nn.Linear(256, classes))


def make_data(n, classes=10, noise=2.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    templates = torch.randn(classes, 3, 32, 32, generator=torch.Generator().manual_seed(123))
    y = torch.randint(0, classes, (n,), generator=g)
    x = templates[y] + noise * torch.randn(n, 3, 32, 32, generator=g)
    return x, y


class SavedBytes:
    """Count the bytes autograd keeps for backward (the activations), by dtype."""
    def __init__(self):
        self.total = 0

    def pack(self, t):
        self.total += t.numel() * t.element_size()
        return t

    def __enter__(self):
        self.ctx = torch.autograd.graph.saved_tensors_hooks(self.pack, lambda t: t)
        self.ctx.__enter__()
        return self

    def __exit__(self, *exc):
        self.ctx.__exit__(*exc)


def train(mode, device, steps, batch, width, lr, seed=0):
    torch.manual_seed(seed)
    model = make_cnn(width).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    dtype = DTYPES[mode]
    use_amp = dtype is not None
    # Loss scaling is only needed for fp16 (narrow exponent). bf16 has fp32's range.
    scaler = torch.amp.GradScaler(device, enabled=(mode == "fp16"))
    x_all, y_all = make_data(steps * batch, seed=seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    losses, times, saved = [], [], 0
    for step in range(steps):
        x = x_all[step * batch:(step + 1) * batch].to(device, non_blocking=True)
        y = y_all[step * batch:(step + 1) * batch].to(device, non_blocking=True)
        t0 = time.perf_counter()
        with SavedBytes() as sb:
            with torch.autocast(device_type=device, dtype=dtype or torch.float32, enabled=use_amp):
                out = model(x)                      # convs / linears run in low precision
                loss = F.cross_entropy(out, y)      # autocast keeps the loss in fp32
        scaler.scale(loss).backward()               # with enabled=False this is loss.backward()
        scaler.step(opt)                            # unscales; skips the step if inf/NaN found
        scaler.update()                             # grows or shrinks the scale
        opt.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        losses.append(loss.item())
        saved = sb.total
        if step == 0:
            out_dtype, loss_dtype = out.dtype, loss.dtype

    # test accuracy on fresh data, under the same autocast setting
    model.eval()
    xt, yt = make_data(2000, seed=seed + 1)
    with torch.no_grad(), torch.autocast(device_type=device, dtype=dtype or torch.float32,
                                         enabled=use_amp):
        acc = (model(xt.to(device)).argmax(1).cpu() == yt).float().mean().item()
    warm = min(10, steps // 4)
    res = dict(mode=mode, step_ms=1e3 * statistics.median(times[warm:]),
               total_s=sum(times), saved_mb=saved / 2**20, acc=acc, losses=losses,
               out_dtype=str(out_dtype).replace("torch.", ""),
               loss_dtype=str(loss_dtype).replace("torch.", ""),
               param_dtype=str(next(model.parameters()).dtype).replace("torch.", ""),
               scale=scaler.get_scale() if mode == "fp16" else None)
    if device == "cuda":
        res["peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", choices=list(DTYPES), default=None)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--plot", default=None, help="save the loss curves to this PNG")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    modes = a.modes or (["fp32", "fp16"] if device == "cuda" else ["fp32", "bf16"])
    print(f"torch {torch.__version__}, device {device}"
          + (f" ({torch.cuda.get_device_name()})" if device == "cuda" else
             f", {torch.get_num_threads()} threads"))
    print(f"CNN width {a.width}, batch {a.batch}, {a.steps} steps\n")

    results = [train(m, device, a.steps, a.batch, a.width, a.lr) for m in modes]
    head = f"{'mode':5s} {'params':>7s} {'output':>9s} {'loss':>8s} {'ms/step':>8s} " \
           f"{'total s':>8s} {'saved act. MB':>14s} {'test acc':>9s}"
    if device == "cuda":
        head += f" {'peak MB':>8s}"
    print(head)
    for r in results:
        line = (f"{r['mode']:5s} {r['param_dtype']:>7s} {r['out_dtype']:>9s} {r['loss_dtype']:>8s} "
                f"{r['step_ms']:8.1f} {r['total_s']:8.1f} {r['saved_mb']:14.1f} {r['acc']:9.1%}")
        if device == "cuda":
            line += f" {r['peak_mb']:8.0f}"
        print(line)
    base = results[0]
    for r in results[1:]:
        print(f"\n{r['mode']} vs {base['mode']}: {base['step_ms'] / r['step_ms']:.2f}x faster per step, "
              f"{base['saved_mb'] / r['saved_mb']:.2f}x less activation memory")
        if r["scale"] is not None:
            print(f"final GradScaler scale: {r['scale']:.0f}")

    print("\nloss every 20 steps (mean of the 20):")
    print("step  " + "  ".join(f"{r['mode']:>6s}" for r in results))
    for s in range(0, a.steps, 20):
        print(f"{s + 20:4d}  " + "  ".join(f"{statistics.mean(r['losses'][s:s + 20]):6.3f}"
                                          for r in results))
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 13, "svg.fonttype": "path"})
        fig, ax = plt.subplots(figsize=(9, 4.2))
        colors = {"fp32": "#2f6fb0", "bf16": "#e08a1e", "fp16": "#2e7d5b"}
        for r in results:
            ax.plot(r["losses"], color=colors[r["mode"]], lw=0.8, alpha=0.25)
            k = 10                                             # running mean over 10 steps
            smooth = [statistics.mean(r["losses"][max(0, i - k + 1):i + 1]) for i in range(len(r["losses"]))]
            ax.plot(smooth, color=colors[r["mode"]], lw=2.2, label=f"{r['mode']} ({r['step_ms']:.0f} ms/step)")
        ax.set_xlabel("step"); ax.set_ylabel("training loss (running mean of 10)")
        ax.set_yscale("log"); ax.legend(frameon=False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout(); fig.savefig(a.plot, dpi=150)
        print(f"saved {a.plot}")


if __name__ == "__main__":
    main()
