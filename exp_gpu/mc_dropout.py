# Extension: MC dropout on the trained CIFAR-10 nets (dropout kept on at test time, T passes).
# Compares the usual deterministic net (weight scaling) with the MC average:
# test error vs T, and whether the uncertainty separates errors and OOD inputs (SVHN).
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torchvision import datasets

from common.data import load_cifar10, preprocess_like_cifar10
from common.models import ConvNet
from common.train import get_device
from exp_gpu.train_cifar import VARIANTS


@torch.no_grad()
def predict(model, X, dropout_on, batch_size=1000):
    model.train(dropout_on)
    return torch.cat([F.softmax(model(xb), dim=1).cpu() for xb in X.split(batch_size)])


def entropy(p):
    return -(p * p.clamp(min=1e-12).log()).sum(1)


def uncertainty(probs):
    # probs: (T, n, 10). predictive entropy and mutual information (entropy minus expected entropy)
    mean = probs.mean(0)
    h = entropy(mean)
    return mean, h, h - entropy(probs.flatten(0, 1)).view(probs.shape[:2]).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["all", "fc"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--T-max", type=int, default=50, help="for the error vs T curve")
    ap.add_argument("--checkpoints", default="checkpoints")
    ap.add_argument("--out", default="results/mc_dropout")
    ap.add_argument("--fig", default="report/figures")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.fig, exist_ok=True)

    X, y = load_cifar10()["test"]
    X = X.to(device)
    svhn = datasets.SVHN("data", split="test", download=True)
    X_ood = preprocess_like_cifar10(svhn.data).to(device)  # svhn.data is already (n, 3, 32, 32)

    summary, curves, hists = [], [], {}
    for v in args.variants:
        for seed in args.seeds:
            name = f"{v}_s{seed}"
            model = ConvNet(p=VARIANTS[v]).to(device)
            model.load_state_dict(torch.load(os.path.join(args.checkpoints, name + ".pt"), map_location=device))
            torch.manual_seed(seed)

            det = predict(model, X, False)
            det_ood = predict(model, X_ood, False)
            mc = torch.stack([predict(model, X, True) for _ in range(args.T_max)])
            mc_ood = torch.stack([predict(model, X_ood, True) for _ in range(args.T)])

            # error vs number of samples, same passes reused (prefixes)
            for t in range(1, args.T_max + 1):
                err = 100 * (mc[:t].mean(0).argmax(1) != y).float().mean().item()
                curves.append({"variant": v, "seed": seed, "T": t, "mc_err": err})

            mean, h, mi = uncertainty(mc[:args.T])
            _, h_ood, mi_ood = uncertainty(mc_ood)
            h_det, h_det_ood = entropy(det), entropy(det_ood)
            wrong_det = det.argmax(1) != y
            wrong_mc = mean.argmax(1) != y
            ood_lbl = np.r_[np.zeros(len(h)), np.ones(len(h_ood))]

            row = {
                "variant": v, "seed": seed, "T": args.T,
                "det_err": 100 * wrong_det.float().mean().item(),
                "mc_err": 100 * wrong_mc.float().mean().item(),
                # AUROC: how well the score ranks errors above correct predictions / SVHN above CIFAR
                "auroc_err_det_entropy": roc_auc_score(wrong_det, h_det),
                "auroc_err_mc_entropy": roc_auc_score(wrong_mc, h),
                "auroc_err_mc_mi": roc_auc_score(wrong_mc, mi),
                "auroc_ood_det_entropy": roc_auc_score(ood_lbl, torch.cat([h_det, h_det_ood])),
                "auroc_ood_mc_entropy": roc_auc_score(ood_lbl, torch.cat([h, h_ood])),
                "auroc_ood_mc_mi": roc_auc_score(ood_lbl, torch.cat([mi, mi_ood])),
                "entropy_correct": h[~wrong_mc].mean().item(),
                "entropy_wrong": h[wrong_mc].mean().item(),
                "entropy_ood": h_ood.mean().item(),
            }
            summary.append(row)
            print(name, "  ".join(f"{k} {val:.3f}" for k, val in row.items() if isinstance(val, float)), flush=True)
            if seed == args.seeds[0]:
                hists[v] = {"correct": h[~wrong_mc], "wrong": h[wrong_mc], "SVHN (OOD)": h_ood}

    for fname, rows in [("summary.csv", summary), ("err_vs_T.csv", curves)]:
        with open(os.path.join(args.out, fname), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: round(val, 4) if isinstance(val, float) else val for k, val in r.items()})

    # figure: error vs T (mean over seeds, dashed = deterministic net), entropy histograms
    fig, axes = plt.subplots(1, 1 + len(hists), figsize=(5 * (1 + len(hists)), 4))
    ax = axes[0]
    for i, v in enumerate(args.variants):
        c = f"C{i}"
        curve = np.array([[r["mc_err"] for r in curves if r["variant"] == v and r["seed"] == s]
                          for s in args.seeds]).mean(0)
        ax.plot(range(1, args.T_max + 1), curve, color=c, label=f"{v}: MC dropout")
        det = np.mean([r["det_err"] for r in summary if r["variant"] == v])
        ax.axhline(det, color=c, ls="--", label=f"{v}: weight scaling")
    ax.set_xlabel("T (dropout samples)")
    ax.set_ylabel("test error, %")
    ax.set_title("CIFAR-10 test error")
    ax.legend()
    bins = np.linspace(0, np.log(10), 40)
    for ax, (v, hs) in zip(axes[1:], hists.items()):
        for label, h in hs.items():
            ax.hist(h.numpy(), bins=bins, density=True, histtype="step", lw=1.5, label=label)
        ax.set_xlabel(f"predictive entropy (T={args.T})")
        ax.set_title(f"MC dropout uncertainty, {v}, seed {args.seeds[0]}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.fig, "mc_dropout_cifar.png"), dpi=120)
    print("saved", os.path.join(args.fig, "mc_dropout_cifar.png"))


if __name__ == "__main__":
    main()
