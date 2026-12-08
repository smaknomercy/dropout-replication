# Fig. 9: train and test error vs retention probability p.
# (a) n fixed: runs named fixed_n_p<p>_s<seed>
# (b) pn fixed: runs named fixed_pn_p<p>_s<seed>
# Errors are taken at the epoch with the best val error, averaged over seeds.
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results/p_sweep")
ap.add_argument("--fig", default="report/figures/p_sweep.png")
args = ap.parse_args()

rows = []
for path in glob.glob(os.path.join(args.results, "*.csv")):
    m = re.match(r"fixed_(n|pn)_p([\d.]+)_s(\d+)$", os.path.basename(path)[:-4])
    if not m:
        continue
    df = pd.read_csv(path)
    best = df.loc[df.val_err.idxmin()]
    rows.append({"setup": m.group(1), "p": float(m.group(2)), "seed": int(m.group(3)),
                 "train": best.train_err, "test": best.test_err})
res = pd.DataFrame(rows).groupby(["setup", "p"])[["train", "test"]].mean().reset_index()
res.round(3).to_csv(os.path.join(args.results, "summary.csv"), index=False)
print(res.round(2).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
titles = {"n": "(a) n fixed", "pn": "(b) pn fixed"}
for a, setup in zip(ax, ["n", "pn"]):
    r = res[res.setup == setup].sort_values("p")
    a.plot(r.p, r.test, "o-", color="#257de0", lw=2, ms=6, label="test")
    a.plot(r.p, r.train, "s-", color="#f47230", lw=2, ms=6, label="train")
    a.set_title(titles[setup])
    a.set_xlabel("retention probability p")
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.2)
    a.legend(frameon=False)
ax[0].set_ylabel("error, %")
fig.tight_layout()
os.makedirs(os.path.dirname(args.fig) or ".", exist_ok=True)
fig.savefig(args.fig, dpi=150)
print("saved", args.fig)
