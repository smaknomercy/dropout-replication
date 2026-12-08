# Fig. 9: train/test error vs retention prob p, (a) n fixed, (b) pn fixed. Reads results/p_sweep.
# Errors at the epoch with the best val error, mean +- std over all seeds found (fixed_<n|pn>_p<p>_s<seed>.csv).
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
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
        cfg = json.load(open(path[:-4] + ".json"))
        rows.append({"kind": "fixed_" + m.group(1), "p": float(m.group(2)), "seed": int(m.group(3)),
                     "sizes": " ".join(map(str, cfg["sizes"][1:-1])), "lr": cfg["lr"],
                     "train_err": best.train_err, "test_err": best.test_err})
    runs = pd.DataFrame(rows)
    res = (runs.groupby(["kind", "p", "sizes", "lr"])
           .agg(train_err=("train_err", "mean"), train_std=("train_err", "std"),
                test_err=("test_err", "mean"), test_std=("test_err", "std"),
                n_seeds=("seed", "count"))
           .reset_index().fillna(0).round(3))
    res.to_csv(os.path.join(args.results, "summary.csv"), index=False)
    print(res.to_string(index=False))

    n_seeds = runs.seed.nunique()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    titles = {"fixed_n": "(a) n fixed (2048-2048-2048)", "fixed_pn": "(b) pn fixed (256-256-512)"}
    for ax, (kind, title) in zip(axes, titles.items()):
        r = res[res.kind == kind].sort_values("p")
        ax.errorbar(r.p, r.test_err, yerr=r.test_std, fmt="o-", capsize=3, label="test error")
        ax.errorbar(r.p, r.train_err, yerr=r.train_std, fmt="s--", capsize=3, label="train error")
        ax.set_title(title)
        ax.set_xlabel("p (retention prob of hidden units)")
        ax.set_xticks(sorted(res.p.unique()))
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("classification error, %")
    axes[0].legend()
    seeds = f"mean ± std over {n_seeds} seeds" if n_seeds > 1 else "1 seed"
    fig.suptitle(f"MNIST, effect of dropout rate p ({seeds}, 100 epochs)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.fig) or ".", exist_ok=True)
    fig.savefig(args.fig, dpi=120)
    print("saved", args.fig)


if __name__ == "__main__":
    main()
