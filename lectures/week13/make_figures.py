"""
Week 13 - generate the slide figures (SVG) into ../img/.

Run:  python make_figures.py                 # writes ../img/w13-*.svg
      python make_figures.py --png DIR       # also writes PNG previews into DIR
      python make_figures.py w13-fusion      # only the figures named

All figures are drawn by this script (no third-party images). They are schematic, except
w13-continuous-batching, which plots the scheduler of 04_batching_sim.py on 10 small requests.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib
sim = importlib.import_module("04_batching_sim")

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "img"

BLUE, ORANGE, GRAY, INK = "#2f6fb0", "#e08a1e", "#6b7280", "#1f2937"
BLUE_L, ORANGE_L, GRAY_L = "#e6eef8", "#fbeedb", "#eef0f3"
GREEN, GREEN_L, RED, RED_L = "#2e7d5b", "#e6f2ec", "#b3402f", "#f7e4e0"
PURPLE, PURPLE_L = "#6d4bb3", "#ede7f6"

plt.rcParams.update({"svg.fonttype": "path", "font.family": "DejaVu Sans",
                     "font.size": 13, "axes.edgecolor": INK})


def box(ax, x, y, w, h, text="", fc=BLUE_L, ec=BLUE, fs=13, lw=1.4, tc=INK, r=0.08, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=tc, weight=weight)


def arrow(ax, x0, y0, x1, y1, color=GRAY, lw=1.6, style="-|>"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                mutation_scale=13))


def blank(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect("equal"); ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def fig_fusion():
    """Eager: every op is its own kernel that reads and writes memory. Compiled: one fused kernel."""
    fig, ax = blank((10.5, 3.9), (-0.3, 31.2), (-0.6, 10.4))
    ax.text(0, 9.6, "eager: 5 kernels, each a round trip to memory", fontsize=14, weight="bold")
    ops = ["x * 2", "+ 1", "gelu", "sigmoid(x)", "*"]
    for i, op in enumerate(ops):
        x = 0.2 + 6.2 * i
        box(ax, x, 6.6, 3.8, 1.6, op, fc=BLUE_L, ec=BLUE, fs=13.5)
        box(ax, x + 4.2, 6.6, 1.6, 1.6, "mem", fc=GRAY_L, ec=GRAY, fs=10.5)
        arrow(ax, x + 3.8, 7.4, x + 4.2, 7.4)
        if i < 4:
            arrow(ax, x + 5.7, 7.4, x + 6.2, 7.4)
    ax.text(0, 3.9, "torch.compile: 1 fused kernel, read x once, write y once", fontsize=14,
            weight="bold")
    box(ax, 0.2, 0.9, 1.9, 1.6, "mem", fc=GRAY_L, ec=GRAY, fs=11)
    arrow(ax, 2.1, 1.7, 3.2, 1.7)
    box(ax, 3.2, 0.9, 19.0, 1.6, "for each element:  y = gelu(x*2 + 1) * sigmoid(x)", fc=GREEN_L,
        ec=GREEN, fs=14)
    arrow(ax, 22.2, 1.7, 23.3, 1.7)
    box(ax, 23.3, 0.9, 1.9, 1.6, "mem", fc=GRAY_L, ec=GRAY, fs=11)
    ax.text(25.8, 1.7, "8.5x faster on\nour CPU (01)", fontsize=12, va="center", color=GREEN)
    return fig


def fig_compile_stack():
    """torch.compile pipeline: Dynamo -> (AOTAutograd) -> Inductor -> Triton / C++."""
    fig, ax = blank((10.5, 4.2), (0, 32), (-0.8, 11.6))
    box(ax, 0.2, 4.4, 4.4, 2.4, "your Python\nmodel code", fc=GRAY_L, ec=GRAY)
    arrow(ax, 4.6, 5.6, 5.6, 5.6)
    box(ax, 5.6, 4.4, 6.0, 2.4, "TorchDynamo\ncaptures an\nFX graph", fc=BLUE_L, ec=BLUE, weight="bold")
    arrow(ax, 11.6, 5.6, 12.6, 5.6)
    box(ax, 12.6, 4.4, 6.0, 2.4, "AOTAutograd\nbackward graph\n(training)", fc=PURPLE_L, ec=PURPLE)
    arrow(ax, 18.6, 5.6, 19.6, 5.6)
    box(ax, 19.6, 4.4, 6.0, 2.4, "TorchInductor\nfuses ops,\nwrites kernels", fc=GREEN_L, ec=GREEN,
        weight="bold")
    arrow(ax, 25.6, 6.2, 26.6, 8.0)
    arrow(ax, 25.6, 5.0, 26.6, 3.2)
    box(ax, 26.6, 7.2, 5.3, 2.0, "Triton kernels\n(GPU)", fc=ORANGE_L, ec=ORANGE)
    box(ax, 26.6, 2.0, 5.3, 2.0, "C++ / OpenMP\n(CPU)", fc=ORANGE_L, ec=ORANGE)
    box(ax, 5.6, 0.0, 6.0, 2.4, "graph break:\nthis part runs\nin plain Python", fc=RED_L, ec=RED,
        fs=12)
    arrow(ax, 8.6, 4.4, 8.6, 2.4, color=RED)
    ax.text(16, 10.6, "model = torch.compile(model)   (default backend: \"inductor\")",
            ha="center", fontsize=14, family="DejaVu Sans Mono")
    return fig


def fig_export_paths():
    """Three ways to run a trained model faster."""
    fig, ax = blank((10.5, 4.2), (0, 30), (-0.6, 11.4))
    box(ax, 0.2, 4.2, 4.8, 2.8, "trained\nPyTorch\nmodel", fc=GRAY_L, ec=GRAY, weight="bold")
    rows = [(8.6, "torch.compile(model)", "stays in Python,\ncompiled at the first call", BLUE_L, BLUE),
            (4.4, "torch.onnx.export(..., dynamo=True)", "model.onnx file ->\nONNX Runtime (any language)",
             GREEN_L, GREEN),
            (0.2, "TensorRT (NVIDIA)", "engine built for one GPU:\nfused layers, fp16 / int8",
             ORANGE_L, ORANGE)]
    for y, how, what, fc, ec in rows:
        arrow(ax, 5.0, 5.6, 6.6, y + 1.2)
        box(ax, 6.6, y, 12.4, 2.4, how, fc=fc, ec=ec, fs=12.5, weight="bold")
        arrow(ax, 19.0, y + 1.2, 19.8, y + 1.2)
        box(ax, 19.8, y, 10.0, 2.4, what, fc="white", ec=ec, fs=12.5)
    ax.text(18.4, 3.6, "ONNX Runtime can also hand the\ngraph to TensorRT (execution provider)",
            fontsize=10.5, color=GRAY, ha="center", va="center")
    return fig


def fig_prefill_decode():
    """Prefill processes the prompt in one pass; decode adds one token per step."""
    fig, ax = blank((10.5, 3.6), (-0.4, 31), (-1.2, 9.4))
    prompt = ["The", "GPU", "is"]
    for i, t in enumerate(prompt):
        box(ax, 0.3 + 2.3 * i, 6.0, 2.1, 1.5, t, fc=BLUE_L, ec=BLUE, fs=12)
    box(ax, 0.1, 2.6, 7.2, 2.2, "PREFILL\nwhole prompt,\none pass", fc=BLUE, ec=BLUE, fs=12,
        tc="white", weight="bold")
    arrow(ax, 3.7, 6.0, 3.7, 4.8)
    words = ["idle", "while", "it", "waits"]
    for k, w in enumerate(words):
        x = 9.4 + 5.4 * k
        box(ax, x, 2.6, 4.4, 2.2, f"DECODE\nstep {k + 1}", fc=ORANGE_L, ec=ORANGE, fs=12)
        box(ax, x + 1.1, 6.0, 2.2, 1.5, w, fc=ORANGE_L, ec=ORANGE, fs=12)
        arrow(ax, x + 2.2, 4.8, x + 2.2, 6.0, color=ORANGE)
        arrow(ax, x - 1.0 if k else 7.3, 3.7, x, 3.7)
    ax.text(3.7, 1.6, "many tokens at once:\ncompute-bound", ha="center", va="center", fontsize=11.5,
            color=BLUE)
    ax.text(19.5, 1.6, "one token per step, all weights read every step: memory-bound",
            ha="center", va="center", fontsize=11.5, color=ORANGE)
    ax.text(3.7, 7.8, "time to first\ntoken (TTFT)", ha="center", va="bottom", fontsize=12, color=INK)
    ax.text(19.5, 8.6, "time per output token (TPOT)", ha="center", fontsize=12, color=INK)
    return fig


def fig_kv_cache():
    """Work per decode step: recompute K,V for all tokens vs reuse the cache and add one row."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    T = 6
    for ax, cached, title in [(axes[0], False, "no cache: step t recomputes t rows"),
                              (axes[1], True, "KV cache: step t computes 1 new row")]:
        for step in range(T):
            for row in range(step + 1):
                new = (row == step) or not cached
                ax.add_patch(Rectangle((step, T - 1 - row), 0.9, 0.9,
                                       fc=(ORANGE if new else BLUE_L), ec=(ORANGE if new else BLUE),
                                       lw=1))
        ax.set_xlim(-0.2, T + 0.1); ax.set_ylim(-0.9, T + 0.2); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(title, fontsize=13)
        ax.text(T / 2, -0.6, "decode step  ->", ha="center", fontsize=11.5, color=GRAY)
        ax.text(-0.15, T / 2, "token", rotation=90, ha="right", va="center", fontsize=11.5, color=GRAY)
    axes[1].text(T + 0.1, 0.5, "orange = computed\nblue = read from\nthe cache", fontsize=11,
                 va="bottom", color=INK)
    fig.tight_layout()
    return fig


def fig_continuous_batching():
    """Slots over time for static vs continuous batching, 10 requests on 4 slots."""
    lens = [3, 9, 4, 6, 2, 8, 3, 5, 7, 2]
    B = 4
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 4.4))
    cmap = plt.get_cmap("tab10")
    for ax, fn, name in [(axes[0], sim.static, "static batching"),
                         (axes[1], sim.continuous, "continuous batching")]:
        _, _, steps, busy, tl = fn(lens, B)
        for s, slots in enumerate(tl):
            for j, i in enumerate(slots):
                if i is None:
                    ax.add_patch(Rectangle((s, B - 1 - j), 0.92, 0.85, fc=GRAY_L, ec="none"))
                else:
                    ax.add_patch(Rectangle((s, B - 1 - j), 0.92, 0.85, fc=cmap(i % 10), ec="none",
                                           alpha=0.85))
                    ax.text(s + 0.46, B - 1 - j + 0.42, f"R{i}", ha="center", va="center",
                            fontsize=8.5, color="white")
        ax.set_xlim(-2.6, 27); ax.set_ylim(-0.2, B + 0.1); ax.axis("off")
        ax.set_title(f"{name}: {steps} steps, {busy / (steps * B):.0%} of slots busy", fontsize=13,
                     loc="left")
        for j in range(B):
            ax.text(-0.3, B - 1 - j + 0.42, f"slot {j}", ha="right", va="center", fontsize=11)
    axes[1].text(26.8, 1.0, "grey = empty slot\n(still costs a step)", ha="right", fontsize=11,
                 color=GRAY)
    fig.tight_layout()
    return fig


def fig_cuda_vs_triton():
    """10 elements, 4 per block: CUDA gives each element its own thread, Triton gives each
    program a whole block (the same run as part 1 of 05_triton_kernels.py)."""
    fig, ax = blank((10.5, 4.6), (0, 32), (-0.4, 13.6))
    cell, gap, ggap = 1.9, 0.15, 1.6
    gw = 4 * cell + 3 * gap
    x0 = (32 - (3 * gw + 2 * ggap)) / 2
    ax.text(16, 12.9, "CUDA (Week 8): you write the work of ONE thread = one element",
            ha="center", fontsize=14, weight="bold", color=BLUE)
    for b in range(3):
        gx = x0 + b * (gw + ggap)
        ax.text(gx + gw / 2, 10.6, f"block {b}", ha="center", fontsize=12.5, color=GRAY)
        for t in range(4):
            i = 4 * b + t
            idle = i >= 10
            box(ax, gx + t * (cell + gap), 8.4, cell, 1.7, "idle" if idle else f"i={i}",
                fc=GRAY_L if idle else BLUE_L, ec=GRAY if idle else BLUE, fs=12)
    ax.text(16, 7.2, "each thread computes  i = blockIdx.x * blockDim.x + threadIdx.x;   if (i < n) ...",
            ha="center", fontsize=12, family="DejaVu Sans Mono", color=INK)
    ax.text(16, 5.7, "Triton: you write the work of ONE program = a whole block of elements",
            ha="center", fontsize=14, weight="bold", color=GREEN)
    for b in range(3):
        gx = x0 + b * (gw + ggap)
        box(ax, gx - 0.25, 1.4, gw + 0.5, 2.9, "", fc="white", ec=GREEN, lw=1.8, r=0.15)
        ax.text(gx + gw / 2, 4.75, f"program {b}", ha="center", fontsize=12.5, color=GREEN)
        for t in range(4):
            i = 4 * b + t
            off = i >= 10
            box(ax, gx + t * (cell + gap), 1.8, cell, 1.7, "mask" if off else str(i),
                fc=RED_L if off else GREEN_L, ec=RED if off else GREEN, fs=12)
    ax.text(16, 0.2, "each program computes  offsets = pid * 4 + tl.arange(0, 4);   mask = offsets < n",
            ha="center", fontsize=12, family="DejaVu Sans Mono", color=INK)
    return fig


def fig_kernel_routes():
    """Three ways to get a GPU kernel: Numba CUDA (per thread), Triton (per block) and
    torch.compile (Inductor writes the Triton kernel for you)."""
    fig, ax = blank((10.5, 4.7), (0, 32), (0.6, 14.6))
    mono = "DejaVu Sans Mono"
    ax.text(11.2, 13.8, "what YOU write", ha="center", fontsize=12, weight="bold", color=INK)
    ax.text(21.3, 13.8, "compiler", ha="center", fontsize=12, weight="bold", color=INK)
    ax.text(28.9, 13.8, "runs on", ha="center", fontsize=12, weight="bold", color=INK)
    rows = [(10.0, "Numba CUDA\n(Week 8)", BLUE, BLUE_L,
             "the work of ONE THREAD", "i = cuda.grid(1)\nif i < n: y[i] = 2*x[i] + 1",
             "Numba\nshared memory, coalescing:\nyou arrange them"),
            (5.6, "Triton\n(today)", GREEN, GREEN_L,
             "the work of ONE BLOCK", "offs = pid*B + tl.arange(0, B)\ntl.store(y+offs, 2*x+1, mask)",
             "Triton\nthreads, coalescing,\nshared memory: automatic"),
            (1.2, "torch.compile\n(today)", ORANGE, ORANGE_L,
             "nothing GPU-specific", "y = 2 * x + 1\n(plain PyTorch)",
             "Dynamo + Inductor\nfuse the ops, then\nwrite a Triton kernel")]
    for y, name, ec, fc, what, code, comp in rows:
        box(ax, 0.2, y, 4.8, 3.0, name, fc=fc, ec=ec, fs=11.5, weight="bold")
        box(ax, 5.6, y, 11.2, 3.0, "", fc="white", ec=ec, lw=1.6)
        ax.text(11.2, y + 2.35, what, ha="center", va="center", fontsize=11, weight="bold", color=ec)
        ax.text(11.2, y + 1.05, code, ha="center", va="center", fontsize=9.6, family=mono, color=INK)
        arrow(ax, 16.8, y + 1.5, 17.6, y + 1.5)
        box(ax, 17.6, y, 7.4, 3.0, comp, fc=fc, ec=ec, fs=9.6)
    for y in (10.0, 5.6):
        arrow(ax, 25.0, y + 1.5, 25.8, y + 1.5)
        box(ax, 25.8, y + 0.4, 6.0, 2.2, "GPU code (PTX)\nNVIDIA GPU", fc=GRAY_L, ec=GRAY, fs=10)
    arrow(ax, 21.3, 4.2, 21.3, 5.6, color=ORANGE, lw=2.2)
    ax.text(21.7, 4.9, "a Triton kernel", ha="left", va="center", fontsize=9.6, color=ORANGE,
            weight="bold")
    box(ax, 25.8, 1.6, 6.0, 2.2, "on a CPU: C++ /\nOpenMP loop instead", fc=GRAY_L, ec=GRAY, fs=10)
    arrow(ax, 25.0, 2.7, 25.8, 2.7)
    return fig


def fig_deploy_path():
    """The deployment path from a trained model to a user, and where today's tools sit."""
    fig, ax = blank((10.5, 3.7), (0, 32), (0.2, 11.6))
    stages = [("train", "weights + code\n(model.pt)", "Weeks 10-12:\nDDP, FSDP", GRAY, GRAY_L),
              ("optimise", "compile,\nquantise", "torch.compile,\nTriton, INT8", BLUE, BLUE_L),
              ("package", "keep PyTorch,\nor export a file", "torch.export,\nONNX export", PURPLE, PURPLE_L),
              ("run", "an engine\nruns it", "ONNX Runtime,\nTensorRT", GREEN, GREEN_L),
              ("serve", "batch users,\nschedule, API", "KV cache,\nbatching, vLLM", ORANGE, ORANGE_L)]
    w, g = 5.6, 0.9
    for k, (name, what, today, ec, fc) in enumerate(stages):
        x = 0.2 + k * (w + g)
        box(ax, x, 5.0, w, 4.6, "", fc=fc, ec=ec, lw=1.6)
        ax.text(x + w / 2, 8.55, name, ha="center", va="center", fontsize=12.5, weight="bold", color=ec)
        ax.text(x + w / 2, 6.45, what, ha="center", va="center", fontsize=9.8, color=INK)
        ax.text(x + w / 2, 2.9, today, ha="center", va="center", fontsize=9.8, color=ec, weight="bold")
        if k < 4:
            arrow(ax, x + w + 0.08, 7.3, x + w + g - 0.08, 7.3)
    ax.text(16, 4.5, "tools for each stage", ha="center", va="center", fontsize=9.8, color=GRAY)
    ax.text(16, 10.9, "deployment: put a trained model where users can call it", ha="center",
            fontsize=12.5, color=INK)
    ax.text(16, 0.9, "where it runs:  cloud GPU  ·  CPU server  ·  phone or edge device", ha="center",
            fontsize=10.5, color=GRAY)
    return fig


def fig_deploy_targets():
    """One trained model, five roads: torch.compile (just in time) or torch.export (ahead of time)."""
    fig, ax = blank((10.5, 4.6), (0, 32), (-1.2, 13.4))
    cols = [(6.0, 5.4), (13.0, 5.6), (20.2, 3.2), (25.0, 6.8)]
    for (x, w), head in zip(cols, ["capture", "compile or convert", "file you ship", "where it runs"]):
        ax.text(x + w / 2, 12.9, head, ha="center", va="center", fontsize=10.5, color=GRAY, weight="bold")
    box(ax, 0.1, 5.2, 4.4, 2.8, "trained\nPyTorch\nmodel", fc=GRAY_L, ec=GRAY, fs=11.5, weight="bold")
    h = 1.9
    # just in time: stay in Python
    yj = 10.0
    box(ax, 6.0, yj, 5.4, h, "torch.compile\n(just in time)", fc=BLUE_L, ec=BLUE, fs=10.5)
    box(ax, 13.0, yj, 5.6, h, "Inductor, at the\nfirst call", fc=BLUE_L, ec=BLUE, fs=10.5)
    box(ax, 20.2, yj, 3.2, h, "none\n(Python)", fc="white", ec=BLUE, fs=10)
    box(ax, 25.0, yj, 6.8, h, "Python server\n(PyTorch installed)", fc="white", ec=BLUE, fs=10.5)
    arrow(ax, 4.5, 7.4, 6.0, yj + h / 2)
    for x0, x1 in [(11.4, 13.0), (18.6, 20.2), (23.4, 25.0)]:
        arrow(ax, x0 + 0.05, yj + h / 2, x1 - 0.05, yj + h / 2)
    # ahead of time: one exported graph, three roads
    box(ax, 6.0, 0.4, 5.4, 8.0, "torch.export\n\none whole\ngraph,\nahead of time", fc=PURPLE_L, ec=PURPLE,
        fs=10.5)
    arrow(ax, 4.5, 6.0, 6.0, 5.6)
    roads = [(6.3, "AOTInductor", ".pt2", "C++ server\n(no Python)", GREEN, GREEN_L),
             (3.4, "ExecuTorch\n+ a backend", ".pte", "phone, edge\ndevice", ORANGE, ORANGE_L),
             (0.5, "ONNX exporter", ".onnx", "ONNX Runtime,\nTensorRT, OpenVINO", RED, RED_L)]
    for y, comp, f, where, ec, fc in roads:
        box(ax, 13.0, y, 5.6, h, comp, fc=fc, ec=ec, fs=10.5)
        box(ax, 20.2, y, 3.2, h, f, fc="white", ec=ec, fs=11.5, weight="bold")
        box(ax, 25.0, y, 6.8, h, where, fc="white", ec=ec, fs=10.5)
        for x0, x1 in [(11.4, 13.0), (18.6, 20.2), (23.4, 25.0)]:
            arrow(ax, x0 + 0.05, y + h / 2, x1 - 0.05, y + h / 2)
    ax.text(16, -0.75, "serving systems (NVIDIA Triton Inference Server, vLLM) add batching and an API on top",
            ha="center", va="center", fontsize=10, color=GRAY)
    return fig


TEXT_SCALE = {"w13-fusion": 1.15, "w13-compile-stack": 1.1, "w13-export-paths": 1.1,
              "w13-prefill-decode": 1.3, "w13-continuous-batching": 1.2, "w13-kv-cache": 1.15,
              "w13-cuda-vs-triton": 1.1, "w13-kernel-routes": 1.15, "w13-deploy-path": 1.3,
              "w13-deploy-targets": 1.25}

FIGS = {"w13-fusion": fig_fusion, "w13-compile-stack": fig_compile_stack,
        "w13-export-paths": fig_export_paths, "w13-prefill-decode": fig_prefill_decode,
        "w13-kv-cache": fig_kv_cache, "w13-continuous-batching": fig_continuous_batching,
        "w13-cuda-vs-triton": fig_cuda_vs_triton,
        "w13-kernel-routes": fig_kernel_routes,
        "w13-deploy-path": fig_deploy_path,
         "w13-deploy-targets": fig_deploy_targets}

if __name__ == "__main__":
    png = Path(sys.argv[sys.argv.index("--png") + 1]) if "--png" in sys.argv else None
    OUT.mkdir(parents=True, exist_ok=True)
    if png:
        png.mkdir(parents=True, exist_ok=True)
    only = [a for a in sys.argv[1:] if a in FIGS]       # e.g. python make_figures.py w13-fusion
    for name, fn in FIGS.items():
        if only and name not in only:
            continue
        fig = fn()
        for t in fig.findobj(matplotlib.text.Text):      # slides are viewed from afar: bigger text
            t.set_fontsize(t.get_fontsize() * TEXT_SCALE.get(name, 1.0))
        fig.savefig(OUT / f"{name}.svg", format="svg", metadata={"Date": None})
        if png:
            fig.savefig(png / f"{name}.png", dpi=110)
        plt.close(fig)
        print("wrote", OUT / f"{name}.svg")
