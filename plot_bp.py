#!/usr/bin/env python3
"""Slowdown vs. all-in-GPU for every bp_bench strategy, across Zipf skew.

    python plot_bp.py results/bp_a*.csv [--out results/figs] [--target 5]

One CSV per skew (alpha is read from the file name, bp_a<alpha>.csv). Times are medians over
batches after the first. The dashed line is the dedup-aware model for the pool,
S = 1 + r * u * (1 - h), with the pool's measured hit rate h and unique fraction u.
"""
import argparse
import csv
import os
import re
import statistics

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from plot_bench import INK2, MUTED, AXIS, NAIVE, PINNED, ZEROCOPY, save

FIRST = "#ee7fac"  # categorical slot 5
R = 417.0 / 12.85  # B_device / B_fetch: dev_gather_ro / zc_gather_ro, results/figs/summary.md
SERIES = [  # strategy, label, color, marker
    ("ondemand", "1 cudaMemcpy per id", NAIVE, "^"),
    ("first_lru", "First buffer pool (LRU)", FIRST, "s"),
    ("pool_lru", "Batched buffer pool (LRU)", PINNED, "o"),
    ("zerocopy", "Zero-copy, no cache", ZEROCOPY, "D"),
]


def load(path, warmup=1):
    by = {}
    for r in csv.DictReader(open(path)):
        if int(r["batch"]) >= warmup:
            by.setdefault(r["strategy"], []).append(r)
    med = {s: statistics.median(float(r["ms"]) for r in rs) for s, rs in by.items()}
    pool = by["pool_lru"]
    uniq = sum(int(r["unique"]) for r in pool)
    miss = sum(int(r["misses"]) for r in pool)
    per_batch = int(re.search(r"x (\d+) ids", open(path.replace(".csv", "_log.txt")).read()).group(1))
    ids = len(pool) * per_batch
    return med, 1 - miss / uniq, uniq / ids, int(pool[0]["cache_rows"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+")
    p.add_argument("--out", default="results/figs")
    p.add_argument("--target", type=float, default=5)
    a = p.parse_args()

    runs = sorted((float(re.search(r"bp_a([\d.]+)\.csv", c).group(1)), load(c)) for c in a.csv)
    alphas = [al for al, _ in runs]
    slow = {s: [m[s] / m["device"] for _, (m, *_) in runs] for s, *_ in SERIES}
    model = [1 + R * u * (1 - h) for _, (_, h, u, _) in runs]
    cache_rows = runs[0][1][3]

    print(f"{'alpha':>5} {'hit':>6} {'u':>6} {'model':>7} " + " ".join(f"{s:>10}" for s, *_ in SERIES))
    for i, (al, (_, h, u, _)) in enumerate(runs):
        print(f"{al:>5g} {h:>6.3f} {u:>6.3f} {model[i]:>6.1f}x " +
              " ".join(f"{slow[s][i]:>9.0f}x" for s, *_ in SERIES))

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for s, label, color, marker in SERIES:
        ax.plot(alphas, slow[s], color=color, marker=marker, markersize=6, markeredgecolor="white",
                markeredgewidth=1.2, label=label, zorder=3)
        ax.annotate(label, xy=(alphas[-1], slow[s][-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK2)
    ax.plot(alphas, model, color=PINNED, linestyle=(0, (4, 3)), linewidth=1.4, zorder=2,
            label="Model for the batched pool, measured h and u")
    ax.annotate("Model, measured h and u", xy=(alphas[-1], model[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=8, color=INK2)

    ax.axhline(a.target, color=AXIS, linewidth=0.9, zorder=1)
    ax.text(alphas[0], a.target, f"{a.target:g}× target", color=MUTED, fontsize=8, va="bottom")
    gap = slow["pool_lru"][-1] / model[-1]
    ax.annotate("", xy=(alphas[-1] - 0.03, slow["pool_lru"][-1]), xytext=(alphas[-1] - 0.03, model[-1]),
                arrowprops=dict(arrowstyle="<->", color=MUTED, linewidth=0.9, shrinkA=2, shrinkB=2))
    ax.text(alphas[-1] - 0.045, (slow["pool_lru"][-1] * model[-1]) ** 0.5, f"{gap:.0f}× overhead",
            ha="right", va="center", fontsize=8, color=INK2)

    ax.set_yscale("log")
    ax.set_ylim(1, 10000)
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000, 10000]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.xaxis.set_major_locator(FixedLocator(alphas))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(alphas[0] - 0.05, alphas[-1] + 0.05)
    ax.set_xlabel("Zipf skew α (higher = more reuse)")
    ax.set_ylabel("Slowdown vs. all-in-GPU (log)")
    ax.set_title(f"Time per batch vs. all-in-GPU, cache = {cache_rows / 2**20:.1f}M rows (10% of table)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.5)
    os.makedirs(a.out, exist_ok=True)
    save(fig, a.out, "fig5_bp_slowdown")


if __name__ == "__main__":
    main()
