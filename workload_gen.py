"""
Each batch is T*h*k row ids drawn i.i.d. from a Zipf(alpha) over popularity ranks (alpha=0 is
uniform). Ranks map to rows through a random permutation. After every batch, each of the
hot_frac*rows most popular ranks swaps rows with a random cold rank with probability drift,
so the hot set moves over time.
"""
import argparse
import json
import os

import numpy as np


def generate(out, rows, batches, T, h, k, alpha, drift, hot_frac, seed):
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(np.arange(1, rows + 1, dtype=np.float64) ** -alpha)
    cdf /= cdf[-1]
    perm = rng.permutation(rows).astype(np.uint32)  # rank -> row id
    hot = max(1, int(hot_frac * rows))
    per_batch = T * h * k

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "trace.bin"), "wb") as f:
        for _ in range(batches):
            ranks = np.searchsorted(cdf, rng.random(per_batch), side="right")
            perm[ranks].astype("<u4").tofile(f)
            m = min(rng.binomial(hot, drift), rows - hot)
            a = rng.choice(hot, m, replace=False)
            b = hot + rng.choice(rows - hot, m, replace=False)
            perm[a], perm[b] = perm[b], perm[a].copy()

    meta = dict(rows=rows, batches=batches, T=T, h=h, k=k, ids_per_batch=per_batch, alpha=alpha,
                drift=drift, hot_frac=hot_frac, seed=seed,
                layout="[batches, T, h, k] uint32 little-endian")
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"wrote {out}: {batches} batches x {per_batch} ids over {rows} rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--rows", type=int, default=1 << 22, help="table rows")
    p.add_argument("--batches", type=int, default=100)
    p.add_argument("--T", type=int, default=1024, help="tokens per batch")
    p.add_argument("--h", type=int, default=4, help="heads")
    p.add_argument("--k", type=int, default=32, help="rows per token per head")
    p.add_argument("--alpha", type=float, default=1.0, help="Zipf skew (0 = uniform)")
    p.add_argument("--drift", type=float, default=0.0, help="chance a hot rank moves, per batch")
    p.add_argument("--hot-frac", type=float, default=0.01, help="hot set size, fraction of rows")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    generate(a.out, a.rows, a.batches, a.T, a.h, a.k, a.alpha, a.drift, a.hot_frac, a.seed)
