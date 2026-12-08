# Fig. 10: test error vs training set size, with and without dropout.
# Test error is taken at the epoch with the best val error, mean +- std over seeds.
import argparse
import glob
import os
import re

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results/data_size")
ap.add_argument("--fig", default="report/figures/data_size.png")
args = ap.parse_args()

rows = []
for path in glob.glob(os.path.join(args.results, "*_n*_s*.csv")):
    m = re.match(r"(nodrop|drop)_n(\d+)_s(\d+)$", os.path.basename(path)[:-4])
    if not m:
        continue
    df = pd.read_csv(path)
    best = df.loc[df.val_err.idxmin()]
    rows.append({"model": m.group(1), "n": int(m.group(2)), "seed": int(m.group(3)),
                 "test": best.test_err})
runs = pd.DataFrame(rows)
wide = runs.pivot_table(index=["n", "seed"], columns="model", values="test").reset_index()
wide["gain"] = wide["nodrop"] - wide["drop"]
res = wide.groupby("n").agg(
    nodrop=("nodrop", "mean"), nodrop_std=("nodrop", "std"),
    drop=("drop", "mean"), drop_std=("drop", "std"),
    gain=("gain", "mean"), gain_std=("gain", "std"), seeds=("seed", "count"))
res["rel_gain"] = res["gain"] / res["nodrop"]
res = res.fillna(0)
res.round(3).to_csv(os.path.join(args.results, "summary.csv"))
print(res.round(2).to_string())

fig, ax = plt.subplots(figsize=(5.5, 3.8))
ax.errorbar(res.index, res["nodrop"], yerr=res["nodrop_std"], fmt="o-", color="#257de0",
            lw=2, ms=6, capsize=3, label="no dropout")
ax.errorbar(res.index, res["drop"], yerr=res["drop_std"], fmt="s-", color="#f47230",
            lw=2, ms=6, capsize=3, label="dropout")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xticks(res.index)
ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_yticks([1.5, 2, 3, 5, 10, 20, 35])
ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("training set size")
ax.set_ylabel("test error, %")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.2)
ax.legend(frameon=False)
fig.tight_layout()
os.makedirs(os.path.dirname(args.fig) or ".", exist_ok=True)
fig.savefig(args.fig, dpi=150)
print("saved", args.fig)
