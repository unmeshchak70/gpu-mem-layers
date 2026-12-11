"""WikiText median batch latency after each design iteration, with step speedups.

Numbers come from the report's Iterative Design section. Each step speedup is the
'before' / 'after' pair that the section itself states, so it matches the text.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

KEPT, DROPPED = "#2a78d6", "#b9b8b0"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

# (label, before_ms, after_ms, kept)
steps = [
    ("V0\nbaseline",        None,    387.223, True),
    ("V1\nprealloc",        387.223, 316.085, True),
    ("V2–V3\nbatched\ncopy", 316.085, 52.619, True),
    ("V4–V5\nGPU\nkernels",  52.619,  21.689, True),
    ("V6–V7\nsharding",     11.438,  6.129,   True),
    ("V8\nlocked\nqueue",   6.129,   18.314,  False),
    ("V9–V10\nstreams",     6.129,   5.624,   True),
    ("V11\nhot\ncache",     5.624,   8.101,   False),
    ("V12\natomic\ntasks",  5.624,   5.539,   True),
    ("V13\nno\ncombine", 5.025,  4.817,   True),
    ("V14\nsorted\nreads",  4.802,   4.636,   False),
    ("V15\nzero-copy",      4.803,   2.565,   True),
    ("V16\ndedup",          2.565,   2.466,   True),
]

fig, ax = plt.subplots(figsize=(7.6, 3.5))
xs = range(len(steps))
for x, (label, before, after, kept) in zip(xs, steps):
    ax.bar(x, after, width=0.72, color=KEPT if kept else DROPPED,
           hatch=None if kept else "////", edgecolor="white" if kept else MUTED,
           linewidth=0 if kept else 0.0)
    ax.annotate(f"{after:.3g}", (x, after), xytext=(0, 2), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.5, color=INK2)
    if before is not None:
        s = before / after
        ax.annotate(f"{s:.2f}×", (x, after), xytext=(0, 12), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8,
                    color=INK if kept else MUTED, fontweight="bold" if kept else "normal")

ax.set_yscale("log")
ax.set_ylim(1, 1500)
ax.yaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100, 300, 1000]))
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_ylabel("WikiText median batch latency (ms, log scale)")
ax.set_xticks(list(xs))
ax.set_xticklabels([s[0] for s in steps], fontsize=7.5)
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.6, len(steps) - 0.4)

total = steps[0][2] / steps[-1][2]
ax.text(len(steps) - 0.5, 1000, f"{total:.0f}× faster overall\n(387.2 ms to 2.47 ms)",
        ha="right", va="top", fontsize=8.5, color=INK)
ax.legend(handles=[Patch(color=KEPT, label="Kept"),
                   Patch(facecolor=DROPPED, edgecolor=MUTED, hatch="////",
                         label="Tried and dropped")],
          loc="upper right", bbox_to_anchor=(1.0, 0.82))

out = sys.argv[1]
fig.savefig(out + ".pdf")
fig.savefig(out + ".png")
print("wrote", out + ".pdf/.png")
