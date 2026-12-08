"""
Week 12 - generate the slide figures (SVG) into ../img/.

Run:  python make_figures.py                 # writes ../img/w12-*.svg
      python make_figures.py --png DIR       # also writes PNG previews into DIR
      python make_figures.py w12-pipeline    # only the figures named

All figures are drawn by this script (no third-party images). They are schematic, except
w12-loss-scaling (computed like 05_float_formats.py) and w12-zero-stages (the ZeRO formulas).
w12-amp-loss.svg is written by 06_amp_train.py --plot, not by this script.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "img"

BLUE, ORANGE, GRAY, INK = "#2f6fb0", "#e08a1e", "#6b7280", "#1f2937"
BLUE_L, ORANGE_L, GRAY_L = "#e6eef8", "#fbeedb", "#eef0f3"
GREEN, GREEN_L, RED, RED_L = "#2e7d5b", "#e6f2ec", "#b3402f", "#f7e4e0"
PURPLE, PURPLE_L = "#6d4bb3", "#ede7f6"

plt.rcParams.update({"svg.fonttype": "path", "font.family": "DejaVu Sans",
                     "font.size": 11, "axes.edgecolor": INK})


def box(ax, x, y, w, h, text="", fc=BLUE_L, ec=BLUE, fs=10, lw=1.4, tc=INK, r=0.08, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=tc, weight=weight)


def arrow(ax, x0, y0, x1, y1, color=GRAY, lw=1.4, style="-|>", rad=0.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                mutation_scale=11, connectionstyle=f"arc3,rad={rad}"))


def blank(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_aspect("equal"); ax.axis("off"); fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def fig_split_three_ways():
    """Data, pipeline and tensor parallelism on 2 GPUs: what each GPU holds."""
    fig, ax = blank((10.5, 4.5), (-0.6, 32.1), (-1.5, 12.3))
    titles = ["data parallel (DDP, ZeRO, FSDP)", "pipeline parallel", "tensor parallel"]
    subs = ["whole model on each GPU,\ndifferent samples", "different layers on each GPU,\nmicro-batches flow through",
            "every layer split across GPUs,\nsame samples"]
    for k, x0 in enumerate((0.5, 11.0, 21.5)):
        ax.text(x0 + 4.75, 11.6, titles[k], ha="center", fontsize=11.5, weight="bold", color=INK)
        ax.text(x0 + 4.75, -0.4, subs[k], ha="center", va="center", fontsize=9.5, color=GRAY)
    # data parallel: two full stacks
    for g, x in enumerate((0.5, 5.5)):
        box(ax, x, 1.2, 4.0, 9.4, "", fc=GRAY_L, ec=GRAY, lw=1.0)
        ax.text(x + 2.0, 10.1, f"GPU {g}", ha="center", fontsize=10, weight="bold")
        for i in range(4):
            box(ax, x + 0.5, 1.8 + 2.0 * i, 3.0, 1.5, f"layer {i}", fs=9)
    # pipeline: layers 0-1 on GPU 0, layers 2-3 on GPU 1
    for g, x in enumerate((11.0, 16.0)):
        box(ax, x, 1.2, 4.0, 9.4, "", fc=GRAY_L, ec=GRAY, lw=1.0)
        ax.text(x + 2.0, 10.1, f"GPU {g}", ha="center", fontsize=10, weight="bold")
        for j in range(2):
            i = 2 * g + j
            box(ax, x + 0.5, 1.8 + 2.0 * (i % 2) + 2.0, 3.0, 1.5, f"layer {i}", fs=9,
                fc=ORANGE_L, ec=ORANGE)
    arrow(ax, 15.0, 5.5, 16.0, 5.5, color=ORANGE, lw=2)
    ax.text(15.5, 6.2, "acts", ha="center", fontsize=8.5, color=ORANGE)
    # tensor parallel: half of every layer
    for g, x in enumerate((21.5, 26.5)):
        box(ax, x, 1.2, 4.0, 9.4, "", fc=GRAY_L, ec=GRAY, lw=1.0)
        ax.text(x + 2.0, 10.1, f"GPU {g}", ha="center", fontsize=10, weight="bold")
        for i in range(4):
            box(ax, x + 0.5, 1.8 + 2.0 * i, 3.0, 1.5, f"layer {i}\nhalf {g}", fs=8.5,
                fc=PURPLE_L, ec=PURPLE)
    for i in range(4):
        arrow(ax, 25.0, 2.55 + 2.0 * i, 26.5 + 0.5 - 0.5, 2.55 + 2.0 * i, color=PURPLE, style="<|-|>")
    return fig


def fig_zero_stages():
    """Per-GPU model-state memory for DDP and ZeRO stages 1-3, N = 4 GPUs (ZeRO paper, Fig. 1 style)."""
    N = 4
    fig, ax = blank((10.5, 4.9), (-4.6, 27.2), (-1.6, 13.4))
    parts = [("fp16 params (2 B)", 2, BLUE, BLUE_L), ("fp16 grads (2 B)", 2, ORANGE, ORANGE_L),
             ("fp32 Adam states (12 B)", 12, GREEN, GREEN_L)]
    rows = [("DDP", 0, "16 B/param"), ("ZeRO-1", 1, "4 + 12/N = 7 B"),
            ("ZeRO-2", 2, "2 + 14/N = 5.5 B"), ("ZeRO-3", 3, "16/N = 4 B")]
    unit = 0.62                                   # width per byte at full size
    for r, (name, stage, total) in enumerate(rows):
        y = 10.0 - 3.0 * r
        ax.text(-4.4, y + 0.55, name, fontsize=11.5, weight="bold", va="center")
        ax.text(-4.4, y - 0.35, total, fontsize=8.5, va="center", color=GRAY)
        for g in range(N):
            x = g * 5.6
            ax.add_patch(Rectangle((x, y - 0.1), 5.2, 1.4, fc="white", ec=GRAY, lw=0.8))
            cx = x + 0.1
            for k, (_, b, ec, fc) in enumerate(parts):
                sharded = stage >= {0: 3, 1: 2, 2: 1}[k]   # Adam states from stage 1, grads 2, params 3
                w = b * unit * 0.5 / (N if sharded else 1)
                if sharded:
                    ax.add_patch(Rectangle((cx, y), w, 1.2, fc=ec, ec=ec, lw=0.6))
                else:
                    ax.add_patch(Rectangle((cx, y), w, 1.2, fc=fc, ec=ec, lw=0.9))
                cx += w
            if r == 0:
                ax.text(x + 2.6, 12.0, f"GPU {g}", ha="center", fontsize=10, weight="bold")
    for k, (label, _, ec, fc) in enumerate(parts):
        x = -4.4 + 7.0 * k
        ax.add_patch(Rectangle((x, -1.3), 0.6, 0.6, fc=fc, ec=ec))
        ax.text(x + 0.8, -1.0, label, fontsize=9.5, va="center")
    ax.text(17.6, -1.0, "dark = each GPU keeps only 1/N", fontsize=9.5, va="center", color=INK)
    return fig


def fig_pipeline():
    """GPipe schedule on 4 GPUs: one big batch (M=1) vs 4 micro-batches (M=4). Same time axis."""
    S = 4                                            # pipeline stages
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 4.6))
    for ax, M, title in [(axes[0], 1, "one batch (M = 1): each GPU idle 3/4 of the time, 32 time units"),
                         (axes[1], 4, "4 micro-batches (M = 4): idle (S-1)/(M+S-1) = 3/7 = 43%, 14 time units")]:
        T = 2 * (M + S - 1)
        unit = 4 / M                                 # a micro-batch of 1/M of the batch takes 1/M of the time
        for g in range(S):
            y = S - 1 - g
            ax.add_patch(Rectangle((0, y + 0.08), T * unit, 0.84, fc=GRAY_L, ec="none"))
            for m in range(M):
                tf = g + m                           # forward of micro-batch m on GPU g
                ax.add_patch(Rectangle((tf * unit, y + 0.08), unit, 0.84, fc=BLUE_L, ec=BLUE, lw=1))
                ax.text((tf + 0.5) * unit, y + 0.5, f"F{m}", ha="center", va="center", fontsize=8.5)
                tb = (M + S - 1) + (S - 1 - g) + (M - 1 - m)
                ax.add_patch(Rectangle((tb * unit, y + 0.08), unit, 0.84, fc=ORANGE_L, ec=ORANGE, lw=1))
                ax.text((tb + 0.5) * unit, y + 0.5, f"B{m}", ha="center", va="center", fontsize=8.5)
            ax.text(-0.3, y + 0.5, f"GPU {g}", ha="right", va="center", fontsize=10)
        ax.set_xlim(-3.2, 35.5); ax.set_ylim(-0.1, S + 0.1); ax.axis("off")
        ax.set_title(title, fontsize=10.5, loc="left", color=INK)
        ax.text(T * unit + 0.3, 2.0, "optimizer\nstep", fontsize=8.5, color=GRAY, va="center")
    axes[1].text(20, 2.0, "grey = idle (the bubble)", fontsize=9.5, color=GRAY, va="center")
    fig.tight_layout()
    return fig


def fig_tensor_parallel():
    """Megatron MLP on 2 GPUs: W1 split by columns, W2 split by rows, one all-reduce."""
    fig, ax = blank((10.5, 4.2), (0, 30), (-0.6, 11.4))
    box(ax, 0.3, 4.4, 2.8, 2.0, "X\n(full)", fc=GRAY_L, ec=GRAY, fs=10, weight="bold")
    for g, y in enumerate((7.2, 1.2)):
        c, cl = (BLUE, BLUE_L) if g == 0 else (PURPLE, PURPLE_L)
        ax.text(4.0, y + 2.9, f"GPU {g}", fontsize=10, weight="bold", color=c)
        arrow(ax, 3.1, 5.4, 4.0, y + 1.2)
        box(ax, 4.0, y, 4.4, 2.4, f"X @ W1[:, part {g}]\ncolumn split",
            fc=cl, ec=c, fs=9)
        arrow(ax, 8.4, y + 1.2, 9.4, y + 1.2)
        box(ax, 9.4, y, 3.4, 2.4, "GeLU\n(local, no\ncommunication)", fc=cl, ec=c, fs=8.5)
        arrow(ax, 12.8, y + 1.2, 13.8, y + 1.2)
        box(ax, 13.8, y, 4.4, 2.4, f"@ W2[part {g}, :]\nrow split",
            fc=cl, ec=c, fs=9)
        arrow(ax, 18.2, y + 1.2, 19.2, y + 1.2)
        box(ax, 19.2, y, 2.6, 2.4, f"partial\nY{g}", fc=cl, ec=c, fs=9.5)
        arrow(ax, 21.8, y + 1.2, 23.2, 5.4)
    box(ax, 23.2, 4.2, 3.0, 2.4, "all-reduce\nY = Y0 + Y1", fc=RED_L, ec=RED, fs=9.5, weight="bold")
    arrow(ax, 26.2, 5.4, 27.2, 5.4)
    box(ax, 27.2, 4.4, 2.5, 2.0, "Y\n(full)", fc=GRAY_L, ec=GRAY, fs=10, weight="bold")
    ax.text(15, -0.3, "each GPU stores half of W1 and half of W2; one all-reduce per MLP forward",
            ha="center", fontsize=10, color=GRAY)
    return fig


def fig_float_formats():
    """Bit layouts: sign, exponent, mantissa for fp32, fp16, bf16, fp8 E4M3, fp8 E5M2."""
    fmts = [("fp32", 8, 23, "max 3.4e38, step at 1 = 1.2e-7"),
            ("fp16", 5, 10, "max 65 504, step at 1 = 9.8e-4"),
            ("bf16", 8, 7, "max 3.4e38, step at 1 = 7.8e-3"),
            ("fp8 E4M3", 4, 3, "max 448"),
            ("fp8 E5M2", 5, 2, "max 57 344")]
    fig, ax = blank((10.5, 4.0), (-5.2, 40.0), (-1.4, 10.6))
    w = 0.72
    for r, (name, e, m, note) in enumerate(fmts):
        y = 9.0 - 2.0 * r
        ax.text(-5.0, y + 0.42, name, fontsize=11, weight="bold", va="center")
        x = 0
        cells = [("s", RED, RED_L)] + [("e", GREEN, GREEN_L)] * e + [("m", BLUE, BLUE_L)] * m
        for _, ec, fc in cells:
            ax.add_patch(Rectangle((x, y), w, 0.85, fc=fc, ec=ec, lw=0.8))
            x += w
        ax.text(x + 0.4, y + 0.42, f"{1 + e + m} bits   {note}", fontsize=9.5, va="center", color=INK)
    for k, (label, ec, fc) in enumerate([("sign", RED, RED_L), ("exponent = range", GREEN, GREEN_L),
                                         ("mantissa = precision", BLUE, BLUE_L)]):
        x = 0.0 + 11.0 * k
        ax.add_patch(Rectangle((x, -1.2), 0.7, 0.7, fc=fc, ec=ec))
        ax.text(x + 1.0, -0.85, label, fontsize=10, va="center")
    return fig


def fig_loss_scaling():
    """Histogram of gradient sizes (log10), fp16's representable range, before and after x 65536."""
    rng = np.random.default_rng(0)
    g = 10 ** rng.normal(-6.5, 1.6, 200_000)              # illustrative gradient sizes
    lg = np.log10(g)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    lo_sub, lo_norm, hi = np.log10(2.0 ** -24), np.log10(2.0 ** -14), np.log10(65504)
    for ax, shift, title in [(axes[0], 0, "as they are: the small ones become 0"),
                             (axes[1], np.log10(65536), "scaled by 2^16: all of them fit")]:
        x = lg + shift
        ax.axvspan(-14, lo_sub, color=RED_L)
        ax.axvspan(lo_sub, lo_norm, color=ORANGE_L)
        ax.axvspan(hi, 8, color=RED_L)
        ax.hist(x, bins=120, range=(-14, 8), color=BLUE, alpha=0.85)
        ax.set_xlim(-14, 8)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("log10 |gradient|")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_yticks([])
        ax.set_xticks([-12, -8, -4, 0, 4])
        ax.text(-13.6, ax.get_ylim()[1] * 0.85, "rounds\nto 0", fontsize=9, color=RED)
        ax.text(hi + 0.2, ax.get_ylim()[1] * 0.85, "inf", fontsize=9, color=RED)
    fig.tight_layout()
    return fig


def fig_quantization():
    """Symmetric int8: map [-max|x|, +max|x|] to [-127, 127]; worked numbers from 07_quantize_int8.py."""
    fig, ax = blank((10.5, 3.6), (-1.5, 31.5), (-1.6, 9.4))
    vals = [-1.0, 0.0, 0.5, 2.54]
    qs = [-50, 0, 25, 127]
    x0, x1 = 1.0, 29.0

    def fx(v):
        return x0 + (v + 2.54) / 5.08 * (x1 - x0)

    for y, lab in [(7.0, "float x"), (1.6, "int8 q")]:
        ax.plot([x0, x1], [y, y], color=INK, lw=1.6)
        ax.text(x0 - 0.3, y + 0.9, lab, fontsize=11, weight="bold", ha="left")
    for t in np.linspace(-2.54, 2.54, 21):
        ax.plot([fx(t)] * 2, [1.45, 1.75], color=GRAY, lw=0.8)
    ax.text(fx(-2.54), 0.6, "-127", ha="center", fontsize=9.5)
    ax.text(fx(-2.54), 6.2, "-2.54", ha="center", fontsize=9.5, color=GRAY)
    for v, q in zip(vals, qs):
        ax.plot(fx(v), 7.0, "o", color=BLUE, ms=8)
        ax.text(fx(v), 7.6, f"{v:g}" if v != 2.54 else "2.54 = max|x|", ha="center", fontsize=10,
                color=BLUE, weight="bold")
        arrow(ax, fx(v), 6.7, fx(v), 2.0, color=BLUE)
        ax.plot(fx(v), 1.6, "s", color=ORANGE, ms=8)
        ax.text(fx(v), 0.6, f"{q}", ha="center", fontsize=10,
                color=ORANGE, weight="bold")
    ax.text(15.0, 4.3, "scale = 2.54 / 127 = 0.02      q = round(x / scale)      x_hat = q x scale",
            ha="center", fontsize=10.5, color=INK, bbox=dict(fc="white", ec=GRAY, boxstyle="round"))
    ax.text(15.0, -1.3, "255 levels; 4 bytes -> 1 byte per weight; the error is at most scale / 2 = 0.01",
            ha="center", fontsize=9.5, color=GRAY)
    return fig


def fig_collectives():
    """The three collectives on 4 ranks, with the numbers of week11/01_collectives.py:
    all_reduce gives the sum everywhere; reduce_scatter + all_gather give the same result."""
    fig, ax = blank((10.5, 4.3), (-0.2, 33.2), (0.3, 14.2))
    cw, ch, g = 1.45, 1.3, 0.15
    xs = [2.6, 10.6, 18.6, 26.6]
    ys = [9.6 - 2.0 * r for r in range(4)]
    heads = ["start", "all_reduce", "reduce_scatter", "all_gather"]
    subs = ["rank r: 10r ... 10r+3", "the sum, everywhere", "rank k: piece k of the sum",
            "all pieces, everywhere"]
    uses = ["", "DDP, tensor parallel", "ZeRO-2/3, FSDP:\ngradient shards", "ZeRO-3, FSDP:\nlayer before use"]
    total = [60, 64, 68, 72]
    for c, x0 in enumerate(xs):
        mid = x0 + 2 * cw + 1.5 * g
        ax.text(mid, 13.4, heads[c], ha="center", fontsize=10.5, weight="bold",
                color=[GRAY, GREEN, ORANGE, BLUE][c], family="DejaVu Sans Mono")
        ax.text(mid, 12.15, subs[c], ha="center", fontsize=8.5, color=GRAY)
        if uses[c]:
            ax.text(mid, 2.55, uses[c], ha="center", va="center", fontsize=8.5, color=INK)
        for r, y in enumerate(ys):
            for k in range(4):
                x = x0 + k * (cw + g)
                if c == 0:
                    box(ax, x, y, cw, ch, str(10 * r + k), fc=GRAY_L, ec=GRAY)
                elif c == 1:
                    box(ax, x, y, cw, ch, str(total[k]), fc=GREEN_L, ec=GREEN)
                elif c == 2:
                    if k == r:
                        box(ax, x, y, cw, ch, str(total[k]), fc=ORANGE_L, ec=ORANGE, weight="bold")
                    else:
                        box(ax, x, y, cw, ch, "", fc="white", ec=GRAY_L)
                else:
                    box(ax, x, y, cw, ch, str(total[k]), fc=BLUE_L, ec=BLUE)
    for r, y in enumerate(ys):
        ax.text(1.2, y + ch / 2, f"rank {r}", ha="center", va="center", fontsize=9.5, color=INK)
    for x0, x1 in ((xs[0], xs[1]), (xs[2], xs[3])):
        arrow(ax, x0 + 4 * cw + 3 * g + 0.25, 6.6, x1 - 0.25, 6.6)
    ax.plot([xs[2] - 0.9, xs[2] - 0.9], [3.3, 13.9], color=GRAY_L, lw=1.2)
    ax.text(16.5, 0.9, "reduce_scatter, then all_gather  =  all_reduce  (same result)",
            ha="center", fontsize=10, color=INK)
    return fig


TEXT_SCALE = {"w12-zero-stages": 1.35, "w12-pipeline": 1.25, "w12-split-three-ways": 1.12,
              "w12-tensor-parallel": 1.1, "w12-collectives": 1.55}

FIGS = {"w12-split-three-ways": fig_split_three_ways, "w12-zero-stages": fig_zero_stages,
        "w12-pipeline": fig_pipeline, "w12-tensor-parallel": fig_tensor_parallel,
        "w12-float-formats": fig_float_formats, "w12-loss-scaling": fig_loss_scaling,
        "w12-quantization": fig_quantization, "w12-collectives": fig_collectives}

if __name__ == "__main__":
    png = Path(sys.argv[sys.argv.index("--png") + 1]) if "--png" in sys.argv else None
    OUT.mkdir(parents=True, exist_ok=True)
    if png:
        png.mkdir(parents=True, exist_ok=True)
    only = [a for a in sys.argv[1:] if a in FIGS]       # e.g. python make_figures.py w12-pipeline
    for name, fn in FIGS.items():
        if only and name not in only:
            continue
        fig = fn()
        for t in fig.findobj(matplotlib.text.Text):      # slides are viewed from afar: bigger text
            t.set_fontsize(t.get_fontsize() * TEXT_SCALE.get(name, 1.3))
        fig.savefig(OUT / f"{name}.svg", format="svg", metadata={"Date": None})
        if png:
            fig.savefig(png / f"{name}.png", dpi=110)
        plt.close(fig)
        print("wrote", OUT / f"{name}.svg")
