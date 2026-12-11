"""Render the four experimental results figures for final_report.tex."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHARTS = [('batch_latency',
  'Batch Latency by Workload',
  ['All in GPU', 'Standalone zero-copy', 'Single pool', 'Sharded pool'],
  [[('WikiText', 0.09), ('Banking77', 0.078), ('SQuAD', 0.086)],
   [('WikiText', 2.616), ('Banking77', 2.611), ('SQuAD', 2.619)],
   [('WikiText', 11.126), ('Banking77', 6.356), ('SQuAD', 1.97)],
   [('WikiText', 2.473), ('Banking77', 1.752), ('SQuAD', 0.806)]]),
 ('optimization_impact',
  'Latency Reduction by Optimization',
  ['Sharding', 'Persistent workers', 'Bulk miss dedup'],
  [[('WikiText', 77.8), ('Banking77', 72.4), ('SQuAD', 59.1)],
   [('WikiText', 3.4), ('Banking77', 6.2), ('SQuAD', 7.3)],
   [('WikiText', 3.4), ('Banking77', 0.2), ('SQuAD', 0.4)]]),
 ('cache_hit_rate',
  'Cache Hit Rate by Zipf Exponent',
  ['1% cache', '5% cache', '10% cache', '25% cache'],
  [[(0.6, 4.0), (0.8, 12.7), (1.0, 43.0), (1.2, 89.4)],
   [(0.6, 16.4), (0.8, 39.5), (1.0, 73.5), (1.2, 93.5)],
   [(0.6, 25.5), (0.8, 49.0), (1.0, 78.9), (1.2, 94.7)],
   [(0.6, 44.7), (0.8, 65.1), (1.0, 86.5), (1.2, 95.6)]]),
 ('fetch_latency',
  'Fetch Latency by Row Count',
  ['Mapped reads', 'Bulk fetch'],
  [[(1.0, 0.0074),
    (16.0, 0.0075),
    (64.0, 0.0111),
    (256.0, 0.0267),
    (1024.0, 0.0876),
    (4096.0, 0.3334),
    (16384.0, 1.3124),
    (65536.0, 5.2306)],
   [(1.0, 0.0262),
    (16.0, 0.0291),
    (64.0, 0.0373),
    (256.0, 0.0566),
    (1024.0, 0.1628),
    (4096.0, 0.6109),
    (16384.0, 2.7399),
    (65536.0, 11.7162)]])]

COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
Y_LABELS = ["Median ms per batch", "Reduction in batch time (%)",
            "Read hit rate (%)", "Median fetch time (ms)"]
OUTPUT = Path(__file__).resolve().parent

plt.rcParams.update({"font.size": 10})

for i, (name, title, labels, series) in enumerate(CHARTS):
    if name == "batch_latency" and (OUTPUT / "batch_latency_runs.txt").exists():
        continue
    fig, ax = plt.subplots(figsize=(6, 2.6), layout="constrained")
    ax.set_title(title)
    ax.set_ylabel(Y_LABELS[i])
    ax.set_axisbelow(True)
    ax.grid(axis="both" if i >= 2 else "y", alpha=0.35)

    if i == 0:
        ax.set_yscale("log")
        ax.set_ylim(0.05, 20)
    elif i == 1:
        ax.set_ylim(0, 85)
    elif i == 2:
        ax.set_xlabel("Zipf exponent")
        ax.set_ylim(0, 100)
    else:
        ax.set_xlabel("Rows fetched")
        ax.set_xscale("log")
        ax.set_yscale("log")

    for j, (label, points) in enumerate(zip(labels, series)):
        x, y = zip(*points)
        if i < 2:
            width = 0.17
            offsets = [k + (j - (len(series) - 1) / 2) * width for k in range(len(x))]
            bottom = 0.05 if i == 0 else 0
            ax.bar(offsets, [v - bottom for v in y], width, bottom=bottom,
                   label=label, color=COLORS[j])
            ax.set_xticks(range(len(x)), x)
        else:
            ax.plot(x, y, color=COLORS[j], marker="o", markersize=5,
                    linewidth=1.5, label=label)

    if i < 2:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
                  ncols=2 if i == 0 else 3, fontsize=8)
    else:
        ax.legend(loc="upper left", fontsize=8)
    fig.savefig(OUTPUT / f"{name}.png", dpi=300)
    plt.close(fig)

# Finite Zipf distribution over the row ranks used by the synthetic traces.
import numpy as np

ranks = np.arange(1, 4_194_304 + 1, dtype=float)
shown = np.unique(np.geomspace(1, ranks.size, 400).astype(int)) - 1
fig, ax = plt.subplots(figsize=(6, 2.6), layout="constrained")
for alpha, color in zip((0.6, 0.8, 1.0, 1.2), COLORS):
    weights = ranks ** -alpha
    ax.loglog(ranks[shown], weights[shown] / weights.sum(), color=color,
              label=f"alpha = {alpha:.1f}")
ax.set(title="Zipf Request Distribution", xlabel="Row popularity rank",
       ylabel="Request probability")
ax.grid(alpha=0.35)
ax.legend(fontsize=8)
fig.savefig(OUTPUT / "zipf_distribution.png", dpi=300)
plt.close(fig)

fig, (capacity, shards) = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
capacity.plot([10, 15, 25], [1.752, 1.516, 1.316], marker="o")
capacity.set(title="(a) Banking77 cache capacity", xlabel="Cache capacity (% of table)",
             ylabel="Median ms per batch", xticks=[10, 15, 25])
shards.plot([8, 16, 32, 64], [2.993, 2.580, np.nan, np.nan],
            marker="o", label="WikiText")
shards.plot([8, 16, 32, 64], [0.837, 0.823, 0.870, 1.031],
            marker="o", label="SQuAD")
shards.set(title="(b) Buffer pool count", xlabel="Number of buffer pools",
           ylabel="Median ms per batch", xscale="log", xticks=[8, 16, 32, 64],
           xticklabels=["8", "16", "32", "64"])
shards.minorticks_off()
shards.legend(fontsize=8)
for ax in (capacity, shards):
    ax.grid(alpha=0.35)
fig.savefig(OUTPUT / "banking77_cache_size.png", dpi=300)
plt.close(fig)

# Three run means per workload. Single and sharded timings are disjoint
# intervals on the batch timeline, excluding profiler aggregation itself.
single_hash = np.array([[[0.008938, 0.888612, 0.015921, 3.045273, 1.650344, 0.001527, 0.000378, 2.973529, 0.419997], [0.008193, 0.892139, 0.017955, 3.049242, 1.657886, 0.001578, 0.000391, 2.966449, 0.422474], [0.00876, 0.891057, 0.015713, 3.047167, 1.663188, 0.001516, 0.000386, 2.965132, 0.419853]], [[0.008406, 0.64802, 0.020103, 0.229166, 0.114327, 0.213443, 0.026115, 0.370859, 0.134831], [0.008017, 0.657457, 0.020904, 0.231568, 0.116821, 0.213478, 0.026481, 0.378749, 0.135498], [0.00853, 0.649322, 0.020195, 0.228727, 0.114556, 0.213215, 0.02717, 0.369031, 0.136045]]])
single_lru = np.array([[[0.008393, 1.39815, 0.018195, 2.835699, 1.509107, 0.001629, 0.000372, 5.170833, 0.386927], [0.008918, 1.423342, 0.017996, 2.801253, 1.502706, 0.001709, 0.00038, 5.221407, 0.387905], [0.009696, 1.396883, 0.017926, 2.804334, 1.496207, 0.001455, 0.000364, 5.163288, 0.388802]], [[0.008466, 1.495633, 0.023088, 0.142838, 0.079131, 0.258923, 0.004679, 0.420008, 0.120892], [0.009634, 1.461273, 0.021403, 0.14332, 0.078107, 0.259649, 0.004573, 0.416692, 0.121218], [0.009506, 1.481925, 0.021894, 0.142834, 0.078451, 0.259683, 0.004648, 0.422411, 0.122868]]])
sharded_hash = np.array([
    [[.089227,2.207500,.017314,.118224],
     [.091103,2.164435,.019139,.120950],
     [.092531,2.183111,.018577,.120890]],
    [[.087872,.712135,.018759,.120399],
     [.089421,.708113,.019079,.120527],
     [.082657,.692479,.017301,.120629]],
])
# Set up tasks/args creation, zero/one/multiple lookups,
# pointer copy, and weighted sum. Merge the two active-lookup segments.
lru_batches = np.array([
    [[.098397,.075549,.081421,2.098161,.019072,.121176],
     [.099787,.089974,.104024,2.097909,.019241,.120312],
     [.184945,.084798,.122378,2.077730,.018542,.120084]],
    [[.100450,.089466,.052296,.549778,.019848,.119867],
     [.097736,.080638,.051108,.553048,.018651,.119637],
     [.096920,.081163,.050025,.562586,.016850,.120626]],
])
sharded_lru = np.stack([
    lru_batches[:, :, 0], lru_batches[:, :, 1],
    lru_batches[:, :, 2:4].sum(axis=2),
    lru_batches[:, :, 4], lru_batches[:, :, 5],
], axis=2)
# Last pthread creation and first worker exit, relative to batch start.
lru_markers = np.array([
    [[.197578,1.848493],[.202388,1.834718],[.277006,1.900800]],
    [[.198451,.565707],[.191856,.566368],[.196577,.573671]],
]).mean(axis=1)
# Hash profiles use the same CSV columns as LRU.
hash_profiles = [
    sorted(OUTPUT.glob(f"sharded_hash_{trace}_*.csv"))
    for trace in ("wikitext", "squad")
]
hash_markers = None
if all(hash_profiles):
    import csv

    def hash_run_mean(path):
        with path.open() as log:
            rows = [
                [float(value) for value in row[1:]]
                for row in csv.reader(log)
                if len(row) == 9 and row[0].isdigit() and int(row[0]) > 0
            ]
        if not rows:
            raise ValueError(f"No timed Hash batches in {path}")
        setup, idle, one, multiple, copy, weighted, launch, exit_time = np.mean(rows, axis=0)
        return [setup, idle, one + multiple, copy, weighted, launch, exit_time]

    hash_runs = np.array([
        np.mean([hash_run_mean(path) for path in paths], axis=0)
        for paths in hash_profiles
    ])
    sharded_hash = hash_runs[:, None, :5]
    hash_markers = hash_runs[:, 5:]

single_labels = [
    "_nolegend_",
    "Classify requested rows as hits or misses",
    "Copy hit indices and launch GPU gather",
    "Deduplicate misses and pack rows on CPU",
    "Copy source and destination indices.\nCopy packed rows if needed, launch fetch.",
    "CPU waits for the hit stream to finish",
    "CPU waits for the miss stream to finish",
    "Evict rows and write new cache entries",
    "Launch weighted sum and wait for output",
]
sharded_labels = ["Partition requests", "Process shards",
                  "Copy row pointers", "Weighted sum"]
for policy, single, sharded, filename in [
    ("Hash", single_hash, sharded_hash, "sharded_phase_breakdown.png"),
    ("LRU", single_lru, sharded_lru, "sharded_phase_breakdown_lru.png"),
]:
    is_lru = policy == "LRU"
    markers = lru_markers if is_lru else hash_markers
    if markers is not None:
        lookup = "FindLRU" if is_lru else "FindHash"
        shard_labels = ["Set up tasks/args", f"No worker in {lookup}",
                        f"1+ workers in {lookup}", "Copy row pointers", "Weighted sum"]
        shard_colors = ["tab:blue", "0.65", "tab:green", "tab:brown", "tab:cyan"]
    else:
        shard_labels = sharded_labels
        shard_colors = ["tab:blue", "tab:green", "tab:brown", "tab:cyan"]
    labels_for_single = single_labels.copy()
    if is_lru:
        labels_for_single[1] = "Classify rows and update LRU recency"
    panels = [
        ("Single pool", single, labels_for_single,
         ["0.65", "tab:green", "tab:purple", "tab:brown", "tab:blue",
          "tab:orange", "gold", "tab:red", "tab:cyan"],
         f"single_pool_phase_breakdown_{policy.lower()}.png", 12.5),
        ("Sharded pool (16 shards)", sharded, shard_labels, shard_colors, filename, 3),
    ]
    for title, runs, labels, colors, output_name, xmax in panels:
        fig, ax = plt.subplots(figsize=(6.5, 2.8), layout="constrained")
        if title == "Single pool":
            xmax = max(xmax, runs.mean(axis=1).sum(axis=1).max() * 1.08)
        left = np.zeros(2)
        for label, values, color in zip(labels, runs.mean(axis=1).T, colors):
            ax.barh(["WikiText", "SQuAD"], values, left=left, color=color, label=label)
            left += values
        for i, total in enumerate(left):
            ax.text(total + .012 * xmax, i, f"{total:.2f}", va="center", fontsize=8)
        if output_name == filename and markers is not None:
            for i, (launch, exit_time) in enumerate(markers):
                ax.vlines(launch, i-.4, i+.4, color="black", linestyle="--",
                          label="Last pthread created" if i == 0 else None)
                ax.vlines(exit_time, i-.4, i+.4, color="black", linestyle=":",
                          label="First worker exit" if i == 0 else None)
        ax.invert_yaxis()
        ax.set(title=f"{policy}: {title}", xlabel="Mean wall-clock ms per batch", xlim=(0, xmax))
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.35)
        handles, names = ax.get_legend_handles_labels()
        fig.legend(handles, names, loc="outside lower center",
                   fontsize=7 if title == "Single pool" else 8, ncols=3)
        fig.savefig(OUTPUT / output_name, dpi=300, bbox_inches="tight", pad_inches=.12)
        plt.close(fig)

# The sweep data stores each run median after excluding batch 0.
sweep_path = OUTPUT / "shard_capacity_runs.txt"
if sweep_path.exists():
    from collections import defaultdict
    from statistics import median

    sweep = defaultdict(list)
    for line in sweep_path.read_text().splitlines():
        trace, policy, pools, capacity, _, ms = line.split()
        if ms != "failed":
            sweep[trace, policy, int(pools), float(capacity)].append(float(ms))

    for by_shards in (True, False):
        fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True,
                                 layout="constrained")
        xs = [1, 2, 4, 8, 16, 32, 64] if by_shards else [1, 5, 10, 15, 25]
        for ax, (trace, title) in zip(
            axes, [("wikitext", "WikiText"), ("squad", "SQuAD"),
                   ("banking77", "Banking77")]
        ):
            for policy in ("hash", "lru", "lfu"):
                times = []
                for x in xs:
                    key = ((trace, policy, x, .10) if by_shards
                           else (trace, policy, 16, x / 100))
                    runs = sweep[key]
                    times.append(median(runs) if runs else np.nan)
                ax.plot(xs, times, marker="o", markersize=4, label=policy.upper())
            ax.set_title(title)
            ax.set_xlabel("Buffer pool count" if by_shards else "Cache capacity (%)")
            if by_shards:
                ax.set_xscale("log", base=2)
            ax.set_xticks(xs, [str(x) for x in xs])
            ax.minorticks_off()
            ax.grid(alpha=.35)
        axes[0].set_ylabel("Median ms per batch")
        axes[-1].legend()
        name = "buffer_pool_count" if by_shards else "buffer_pool_capacity"
        fig.savefig(OUTPUT / f"{name}.png", dpi=300)
        plt.close(fig)

latency_path = OUTPUT / "batch_latency_runs.txt"
if latency_path.exists():
    from collections import defaultdict
    from statistics import mean, median

    latency_runs = defaultdict(list)
    for line in latency_path.read_text().splitlines():
        trace, _, strategy, run_median, run_mean = line.split()
        latency_runs[trace, strategy].append((float(run_median), float(run_mean)))

    strategies = ["device", "zerocopy", "pool_lru", "sharded_lru"]
    labels = ["All in GPU", "Standalone zero-copy", "Single pool", "Sharded pool"]
    traces = ["wikitext", "banking77", "squad"]
    x = np.arange(len(traces))
    fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True, sharey=True,
                             layout="constrained")
    for i, (ax, title, reduce) in enumerate(zip(
        axes, ["Median batch latency", "Mean batch latency"], [median, mean]
    )):
        for j, (strategy, label) in enumerate(zip(strategies, labels)):
            values = [reduce(run[i] for run in latency_runs[trace, strategy])
                      for trace in traces]
            ax.bar(x + (j - 1.5) * .17, np.array(values) - .05, .17, bottom=.05,
                   color=COLORS[j], label=label)
        ax.set(title=title, ylabel="ms per batch", yscale="log", ylim=(.05, 20))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.35)
    axes[-1].set_xticks(x, ["WikiText", "Banking77", "SQuAD"])
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=2, fontsize=8)
    fig.savefig(OUTPUT / "batch_latency.png", dpi=300)
    plt.close(fig)

# Archived pkm-shard-comparison runs, 4 GiB table and 419,424 cache rows.
fig, ax = plt.subplots(figsize=(6, 2.8), layout="constrained")
zipf = [.6, .8, 1.0, 1.2]
ax.plot(zipf, [188.677, 153.418, 99.675, 65.777], marker="o", label="Single pool")
ax.plot(zipf, [53.982, 45.181, 32.677, 26.451], marker="o", label="Sharded pool")
ax.set(title="LRU Latency by Zipf Exponent", xlabel="Zipf exponent",
       ylabel="Median ms per batch", xticks=zipf, ylim=(0, None))
ax.grid(alpha=.35)
ax.legend()
fig.savefig(OUTPUT / "zipf_lru_latency.png", dpi=300)
plt.close(fig)

# Three run means, with batch 0 excluded. No worker finished before
# the end of dispatch in any measured batch.
worker_milestones = np.array([
    [[.104252, 1.589927, .549528], [.124667, 1.679787, .534655],
     [.127747, 1.691563, .514484]],
    [[.106917, .372195, .218306], [.108369, .378257, .216518],
     [.110315, .368148, .230526]],
    [[.121714, 1.048658, .416899], [.106838, 1.014921, .425439],
     [.115139, 1.064855, .367223]],
])
fig, ax = plt.subplots(figsize=(6.5, 2.8), layout="constrained")
left = np.zeros(3)
for label, values, color in zip(
    ["Dispatch workers", "End of dispatch to first exit", "First exit to final join"],
    worker_milestones.mean(axis=1).T, COLORS
):
    ax.barh(["WikiText", "SQuAD", "Banking77"], values, left=left, color=color, label=label)
    left += values
for i, total in enumerate(left):
    ax.text(total + .035, i, f"{total:.2f}", va="center", fontsize=8)
ax.invert_yaxis()
ax.set(title="Sharded LRU Worker Milestones", xlabel="Mean wall-clock ms per batch",
       xlim=(0, 2.65))
ax.set_axisbelow(True)
ax.grid(axis="x", alpha=.35)
handles, names = ax.get_legend_handles_labels()
fig.legend(handles, names, loc="outside lower center", fontsize=8, ncols=3)
fig.savefig(OUTPUT / "lru_worker_milestones.png", dpi=300, bbox_inches="tight", pad_inches=.12)
plt.close(fig)
