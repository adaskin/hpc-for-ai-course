"""
Week 11 - generate the slide figures (SVG) into ../img/.

Run:  python make_figures.py                 # writes ../img/w11-*.svg
      python make_figures.py --png DIR       # also writes PNG previews into DIR

All figures are drawn by this script (no third-party images). They are schematic:
block widths are illustrative, not measurements. The memory figure is computed from the
16 bytes per parameter model in 06_memory_model.py.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "img"

BLUE, ORANGE, GRAY, INK = "#2f6fb0", "#e08a1e", "#6b7280", "#1f2937"
BLUE_L, ORANGE_L, GRAY_L = "#e6eef8", "#fbeedb", "#eef0f3"
GREEN, GREEN_L, RED, RED_L = "#2e7d5b", "#e6f2ec", "#b3402f", "#f7e4e0"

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


def fig_data_parallel():
    """One DDP step on 2 GPUs: shard the batch, local backward, all-reduce, identical update."""
    fig, ax = blank((9.4, 4.6), (0, 19.4), (-0.6, 9.2))
    box(ax, 6.7, 8.0, 6.0, 0.9, "global batch (32 samples)", fc=ORANGE_L, ec=ORANGE, fs=10)
    for i, x in enumerate((1.0, 10.4)):
        arrow(ax, 9.7, 8.0, x + 4.0, 7.0)
        box(ax, x, 6.2, 8.0, 0.8, f"shard {i}: 16 samples", fc=ORANGE_L, ec=ORANGE, fs=9.5)
        box(ax, x, 4.6, 8.0, 1.2, f"GPU {i}\nreplica of the model", fc=BLUE_L, ec=BLUE, fs=10, weight="bold")
        arrow(ax, x + 4.0, 6.2, x + 4.0, 5.8)
        box(ax, x, 3.1, 8.0, 0.9, f"local gradient g{i}", fc=RED_L, ec=RED, fs=10)
        arrow(ax, x + 4.0, 4.6, x + 4.0, 4.0)
        arrow(ax, x + 4.0, 3.1, 9.7, 2.1)
    box(ax, 5.2, 1.2, 9.0, 0.9, "all-reduce: g = (g0 + g1) / 2", fc=GREEN_L, ec=GREEN, fs=10.5, weight="bold")
    for x in (1.0, 10.4):
        arrow(ax, 9.7, 1.2, x + 4.0, 0.4)
        box(ax, x, -0.4, 8.0, 0.8, "same optimizer step, same new weights", fc=GRAY_L, ec=GRAY, fs=9)
    return fig


def fig_ring_allreduce():
    """Ring all-reduce on 4 ranks: two phases, each N-1 steps."""
    fig, ax = blank((9.4, 4.6), (0, 19.4), (-0.6, 9.4))
    cx, cy, R = 4.8, 4.6, 3.1
    pos = [(cx, cy + R), (cx + R, cy), (cx, cy - R), (cx - R, cy)]
    for i, (px, py) in enumerate(pos):
        nx, ny = pos[(i + 1) % 4]
        arrow(ax, px + (nx - px) * 0.28, py + (ny - py) * 0.28, px + (nx - px) * 0.72, py + (ny - py) * 0.72,
              color=BLUE, lw=1.8)
    for i, (px, py) in enumerate(pos):
        ax.add_patch(Circle((px, py), 0.85, fc=BLUE_L, ec=BLUE, lw=1.6))
        ax.text(px, py, f"rank {i}", ha="center", va="center", fontsize=9.5, weight="bold", color=INK)
    ax.text(cx, cy, "each rank sends to\nits right neighbour", ha="center", va="center", fontsize=9, color=GRAY)
    x0 = 10.2
    box(ax, x0, 6.6, 8.6, 2.2, "", fc=ORANGE_L, ec=ORANGE)
    ax.text(x0 + 0.3, 8.3, "phase 1: reduce-scatter", fontsize=10.5, weight="bold", color=INK)
    ax.text(x0 + 0.3, 7.5, "N-1 steps. Send one chunk, add the one you get.", fontsize=9.5, color=INK)
    ax.text(x0 + 0.3, 6.9, "Then each rank owns one fully summed chunk.", fontsize=9.5, color=INK)
    box(ax, x0, 3.8, 8.6, 2.2, "", fc=GREEN_L, ec=GREEN)
    ax.text(x0 + 0.3, 5.5, "phase 2: all-gather", fontsize=10.5, weight="bold", color=INK)
    ax.text(x0 + 0.3, 4.7, "N-1 steps. Pass the summed chunks around.", fontsize=9.5, color=INK)
    ax.text(x0 + 0.3, 4.1, "Then every rank holds the full sum.", fontsize=9.5, color=INK)
    box(ax, x0, 0.4, 8.6, 2.6, "", fc="white", ec=GRAY)
    ax.text(x0 + 0.3, 2.5, "bytes sent per rank", fontsize=10.5, weight="bold", color=INK)
    ax.text(x0 + 0.3, 1.6, "2 (N-1)/N x S", fontsize=12, weight="bold", color=BLUE)
    ax.text(x0 + 0.3, 0.8, "S = gradient size: about 2 S for any N", fontsize=9.5, color=INK)
    return fig


def fig_ddp_overlap():
    """Backward pass with and without bucket-wise overlap of the all-reduce."""
    fig, ax = blank((9.4, 4.4), (0, 19.4), (-1.0, 8.6))
    x0, u = 3.6, 0.85
    ax.text(x0, 8.1, "no overlap: backward finishes, then all gradients are all-reduced", fontsize=10.5,
            weight="bold", color=INK)
    ax.text(x0 - 0.3, 7.0, "compute", ha="right", va="center", fontsize=10, color=INK)
    ax.text(x0 - 0.3, 5.9, "network", ha="right", va="center", fontsize=10, color=INK)
    for k, name in enumerate(("layer 3", "layer 2", "layer 1")):
        box(ax, x0 + k * 3 * u, 6.6, 3 * u - 0.06, 0.8, f"backward {name}", fc=BLUE_L, ec=BLUE, fs=8.5)
    box(ax, x0 + 9 * u, 5.5, 6.0 * u, 0.8, "all-reduce all gradients", fc=GREEN_L, ec=GREEN, fs=8.5)
    ax.text(x0 + 15.3 * u, 5.9, "step ends", fontsize=9.5, color=RED, weight="bold", va="center")

    ax.text(x0, 4.3, "DDP: each bucket is all-reduced as soon as its gradients are ready", fontsize=10.5,
            weight="bold", color=INK)
    ax.text(x0 - 0.3, 3.2, "compute", ha="right", va="center", fontsize=10, color=INK)
    ax.text(x0 - 0.3, 2.1, "network", ha="right", va="center", fontsize=10, color=INK)
    for k, name in enumerate(("layer 3", "layer 2", "layer 1")):
        box(ax, x0 + k * 3 * u, 2.8, 3 * u - 0.06, 0.8, f"backward {name}", fc=BLUE_L, ec=BLUE, fs=8.5)
    for k, name in enumerate(("bucket 1", "bucket 2", "bucket 3")):
        box(ax, x0 + (3 + k * 3) * u, 1.7, 2.0 * u, 0.8, f"all-reduce {name[-1]}", fc=GREEN_L, ec=GREEN, fs=8.5)
    ax.text(x0 + 11.3 * u, 2.1, "step ends (saved time)", fontsize=9.5, color=GREEN, weight="bold", va="center")
    ax.text(9.7, 0.3, "gradients become ready in reverse layer order; buckets follow the same order",
            ha="center", fontsize=9.5, color=GRAY)
    ax.text(9.7, -0.7, "the last bucket cannot be hidden: it is the exposed communication", ha="center",
            fontsize=9.5, color=GRAY)
    return fig


def fig_fsdp_flow():
    """FSDP: shards at rest, all-gather one layer, compute, free it; reduce-scatter gradients."""
    fig, ax = blank((9.4, 4.6), (0, 19.4), (-0.8, 9.2))
    x0, u = 4.0, 1.0
    ax.text(x0, 8.6, "forward: gather one layer at a time, use it, free it", fontsize=10.5, weight="bold", color=INK)
    ax.text(x0 - 0.3, 7.6, "network", ha="right", va="center", fontsize=10, color=INK)
    ax.text(x0 - 0.3, 6.5, "compute", ha="right", va="center", fontsize=10, color=INK)
    ax.text(x0 - 0.3, 5.4, "memory", ha="right", va="center", fontsize=10, color=INK)
    for k in range(3):
        box(ax, x0 + k * 3.8 * u, 7.2, 2.0 * u, 0.8, f"all-gather {k + 1}", fc=GREEN_L, ec=GREEN, fs=8.5)
        box(ax, x0 + (1.8 + k * 3.8) * u, 6.1, 2.6 * u, 0.8, f"layer {k + 1}", fc=BLUE_L, ec=BLUE, fs=9)
        box(ax, x0 + k * 3.8 * u, 5.0, 3.5 * u, 0.8, "full layer in memory", fc=ORANGE_L, ec=ORANGE, fs=7.5)
    ax.text(x0 + 11.6 * u, 5.4, "freed after use", fontsize=9.5, color=GRAY, va="center")

    ax.text(x0, 3.6, "backward: gather again, compute the gradient, reduce-scatter it", fontsize=10.5,
            weight="bold", color=INK)
    ax.text(x0 - 0.3, 2.6, "network", ha="right", va="center", fontsize=10, color=INK)
    ax.text(x0 - 0.3, 1.5, "compute", ha="right", va="center", fontsize=10, color=INK)
    for k, n in enumerate((3, 2, 1)):
        box(ax, x0 + k * 5.0 * u, 2.2, 1.5 * u, 0.8, f"gather {n}", fc=GREEN_L, ec=GREEN, fs=8.2)
        box(ax, x0 + (1.6 + k * 5.0) * u, 1.1, 1.6 * u, 0.8, f"bwd {n}", fc=BLUE_L, ec=BLUE, fs=9)
        box(ax, x0 + (3.3 + k * 5.0) * u, 2.2, 1.5 * u, 0.8, f"scatter {n}", fc=RED_L, ec=RED, fs=8.2)
    ax.text(9.7, -0.4, "at rest every GPU holds only 1/N of the parameters, gradients and optimizer state",
            ha="center", fontsize=9.5, color=GRAY)
    return fig


def fig_memory():
    """Training-state memory per GPU for a 1.5B-parameter model (fp32 + Adam: 16 bytes/param)."""
    params, bpp, limit = 1.5e9, 16, 15.0
    labels = ["DDP", "FSDP\nN=2", "FSDP\nN=4", "FSDP\nN=8"]
    vals = [params * bpp / 1e9 / n for n in (1, 2, 4, 8)]
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    colors = [RED if v > limit else GREEN for v in vals]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    ax.axhline(limit, color=INK, ls="--", lw=1.2)
    ax.text(3.45, limit + 0.5, "T4 memory (about 15 GB)", ha="right", fontsize=10, color=INK)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.0f} GB", ha="center", fontsize=11, weight="bold")
    ax.set_ylabel("training state per GPU (GB)")
    ax.set_ylim(0, 28)
    ax.set_title("1.5B parameters, fp32 weights + gradients + Adam: 16 bytes per parameter (activations not included)",
                 fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


FIGS = {"w11-data-parallel": fig_data_parallel, "w11-ring-allreduce": fig_ring_allreduce,
        "w11-ddp-overlap": fig_ddp_overlap, "w11-fsdp-flow": fig_fsdp_flow, "w11-memory": fig_memory}

if __name__ == "__main__":
    png = Path(sys.argv[sys.argv.index("--png") + 1]) if "--png" in sys.argv else None
    OUT.mkdir(parents=True, exist_ok=True)
    if png:
        png.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGS.items():
        fig = fn()
        fig.savefig(OUT / f"{name}.svg", format="svg")
        if png:
            fig.savefig(png / f"{name}.png", dpi=110)
        plt.close(fig)
        print("wrote", OUT / f"{name}.svg")
