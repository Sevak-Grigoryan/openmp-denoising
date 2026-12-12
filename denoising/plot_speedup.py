"""Plots speedup and efficiency from speedup.csv (written by: denoise --bench).

usage: python plot_speedup.py results/speedup.csv
needs: pip install matplotlib
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/speedup.csv")
rows = defaultdict(list)
with path.open() as f:
    for r in csv.DictReader(f):
        rows[r["method"]].append((int(r["threads"]), float(r["speedup"]), float(r["efficiency"])))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
max_t = max(t for v in rows.values() for t, _, _ in v)
ax1.plot([1, max_t], [1, max_t], "k--", lw=1, label="ideal")
for name, v in rows.items():
    t, s, e = zip(*sorted(v))
    ax1.plot(t, s, "o-", label=name)
    ax2.plot(t, [x * 100 for x in e], "o-", label=name)

ax1.set(title="Speedup", xlabel="threads", ylabel="T(1) / T(p)")
ax2.set(title="Efficiency", xlabel="threads", ylabel="speedup / threads (%)", ylim=(0, 110))
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
    ax.legend()
fig.tight_layout()
out = path.with_suffix(".png")
fig.savefig(out, dpi=130)
print(f"saved {out}")
