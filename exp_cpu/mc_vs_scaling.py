# Fig. 11: averaging k random dropout nets vs one net with scaled weights.
# Uses a model trained in table9.sh (saved with --save).
import argparse
import csv
import json
import os

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common.data import load_mnist
from common.models import MLP
from common.train import get_device


@torch.no_grad()
def predict(model, X, dropout_on):
    model.train(dropout_on)
    return torch.cat([F.softmax(model(xb), dim=1) for xb in X.split(1000)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="dropout_maxnorm_s0")
    ap.add_argument("--results", default="results/table9")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50, 100])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/mc_vs_scaling")
    ap.add_argument("--fig", default="report/figures/mc_vs_scaling.png")
    args = ap.parse_args()

    device = get_device(args.device)
    cfg = json.load(open(os.path.join(args.results, args.run + ".json")))
    model = MLP(cfg["sizes"], cfg["dropout_in"], cfg["dropout_hidden"]).to(device)
    model.load_state_dict(torch.load(f"checkpoints/{args.run}.pt", map_location=device))
    X, y = [t.to(device) for t in load_mnist()["test"]]

    err_scaling = (predict(model, X, False).argmax(1) != y).float().mean().item() * 100
    print(f"weight scaling: {err_scaling:.2f}%")

    errs = np.zeros((args.reps, len(args.ks)))
    for r in range(args.reps):
        torch.manual_seed(r)
        total = torch.zeros(len(y), 10, device=device)
        for i in range(1, max(args.ks) + 1):
            total += predict(model, X, True)
            if i in args.ks:
                errs[r, args.ks.index(i)] = (total.argmax(1) != y).float().mean().item() * 100
    mean, std = errs.mean(0), errs.std(0)
    for k, m, s in zip(args.ks, mean, std):
        print(f"k={k:4d}  {m:.2f} +- {s:.2f}%")

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.dirname(args.fig) or ".", exist_ok=True)
    with open(os.path.join(args.out, args.run + ".csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["k", "mc_err_mean", "mc_err_std", "scaling_err"])
        for k, m, s in zip(args.ks, mean, std):
            wr.writerow([k, round(m, 4), round(s, 4), round(err_scaling, 4)])

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.errorbar(args.ks, mean, yerr=std, fmt="o-", color="#257de0", lw=2, ms=6,
                capsize=3, label="Monte Carlo average of k nets")
    ax.axhline(err_scaling, color="#8a8a8a", lw=1, ls="--", label="weight scaling")
    ax.set_xscale("log")
    ax.set_xticks(args.ks)
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("number of sampled nets k")
    ax.set_ylabel("test error, %")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.fig, dpi=150)
    print("saved", args.fig)


if __name__ == "__main__":
    main()
