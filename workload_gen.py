import json
from pathlib import Path

import numpy as np
from scipy.stats import zipfian


def generate(rows, alpha, seed, hot_frac, drift, batches, tokens, heads, topK):
    out=Path(__file__).parent

    rng = np.random.default_rng(seed)
    row_ids = rng.permutation(rows).astype("<u4") 
    hot_count = max(1, int(rows * hot_frac))
    cold_count = rows - hot_count

    with (out / "trace.bin").open("wb") as f:
        for _ in range(batches):
            ranks = zipfian.rvs(a=alpha, n=rows, size=tokens*heads*topK, random_state=rng) - 1
            row_ids[ranks].tofile(f)

            # Swap hot and cold rows so the popular IDs can change.
            swaps = rng.binomial(hot_count, drift)
            hot_swaps = rng.choice(hot_count, swaps, replace=False)
            cold_swaps = hot_count + rng.choice(cold_count, swaps, replace=False)
            row_ids[hot_swaps], row_ids[cold_swaps] = row_ids[cold_swaps], row_ids[hot_swaps]