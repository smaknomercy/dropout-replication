# Fig. 9: train/test error vs retention prob p, (a) n fixed, (b) pn fixed. Reads results/p_sweep.
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PS = [0.1, 0.3, 0.5, 0.7, 0.9]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/p_sweep")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig", default="report/figures/p_sweep.png")
    args = ap.parse_args()

    rows = []
    for kind in ["fixed_n", "fixed_pn"]:
        for p in PS:
            name = f"{kind}_p{p}_s{args.seed}"
            df = pd.read_csv(os.path.join(args.results, name + ".csv"))
            cfg = json.load(open(os.path.join(args.results, name + ".json")))
            rows.append({"kind": kind, "p": p, "sizes": " ".join(map(str, cfg["sizes"][1:-1])),
                         "lr": cfg["lr"], "train_err": df.train_err.iloc[-1],
                         "test_err": df.test_err.iloc[-1]})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.results, "summary.csv"), index=False)
    print(res.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    titles = {"fixed_n": "(a) n fixed (2048-2048-2048)", "fixed_pn": "(b) pn fixed (256-256-512)"}
    for ax, (kind, title) in zip(axes, titles.items()):
        r = res[res.kind == kind]
        ax.plot(r.p, r.test_err, "o-", label="test error")
        ax.plot(r.p, r.train_err, "s--", label="train error")
        ax.set_title(title)
        ax.set_xlabel("p (retention prob of hidden units)")
        ax.set_xticks(PS)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("classification error, %")
    axes[0].legend()
    fig.suptitle("MNIST, effect of dropout rate p (1 seed, 100 epochs)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.fig), exist_ok=True)
    fig.savefig(args.fig, dpi=120)
    print("saved", args.fig)


if __name__ == "__main__":
    main()
