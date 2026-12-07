# Figs 7-8: features and sparsity of an autoencoder with one hidden layer
# of 256 ReLUs, trained with and without dropout (p = 0.5 on the hidden layer).
# The paper doesn't give the optimizer or number of epochs, we use Adam, 50 epochs.
import argparse
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.data import load_mnist, batches
from common.train import get_device


class AE(nn.Module):
    def __init__(self, hidden=256, p=1.0):
        super().__init__()
        self.enc = nn.Linear(784, hidden)
        self.drop = nn.Dropout(1 - p)
        self.dec = nn.Linear(hidden, 784)

    def forward(self, x):
        h = F.relu(self.enc(x))
        return self.dec(self.drop(h)), h


def train(p, X, X_test, args, device):
    torch.manual_seed(args.seed)
    model = AE(args.hidden, p).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    g = torch.Generator().manual_seed(args.seed)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        for xb, _ in batches(X, X, 100, generator=g):
            out, _ = model(xb)
            loss = F.binary_cross_entropy_with_logits(out, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 10 == 0 or epoch == 1:
            print(f"p={p}  epoch {epoch:3d}  test loss {test_loss(model, X_test):.4f}  {time.time() - t0:.1f}s")
    return model


@torch.no_grad()
def test_loss(model, X):
    model.eval()
    out, _ = model(X)
    return F.binary_cross_entropy_with_logits(out, X).item()


@torch.no_grad()
def hidden(model, X):
    model.eval()
    return model(X)[1].cpu().numpy()


def filter_grid(W, n=10):
    W = W[: n * n].reshape(-1, 28, 28)
    W = (W - W.min(axis=(1, 2), keepdims=True)) / (np.ptp(W, axis=(1, 2), keepdims=True) + 1e-8)
    grid = np.ones((n * 29 + 1, n * 29 + 1))
    for i, w in enumerate(W):
        r, c = divmod(i, n)
        grid[1 + r * 29: 1 + r * 29 + 28, 1 + c * 29: 1 + c * 29 + 28] = w
    return grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/autoencoder")
    ap.add_argument("--figdir", default="report/figures")
    args = ap.parse_args()

    device = get_device(args.device)
    d = load_mnist()
    X = d["train"][0].to(device)
    X_test = d["test"][0].to(device)

    models = {"no dropout": train(1.0, X, X_test, args, device),
              "dropout": train(0.5, X, X_test, args, device)}

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)
    acts = {k: hidden(m, X_test) for k, m in models.items()}
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "test_loss", "mean_activation", "frac_zero"])
        for k, m in models.items():
            a = acts[k]
            row = [k, round(test_loss(m, X_test), 5), round(float(a.mean()), 4), round(float((a == 0).mean()), 4)]
            wr.writerow(row)
            print(row)

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    for a, (k, m) in zip(ax, models.items()):
        a.imshow(filter_grid(m.enc.weight.detach().cpu().numpy()), cmap="gray")
        a.set_title(k)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figdir, "ae_filters.png"), dpi=150)

    colors = {"no dropout": "#257de0", "dropout": "#f47230"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    # same bins for both models so the shapes are comparable
    bins_mean = np.linspace(0, max(a.mean(1).max() for a in acts.values()), 60)
    bins_all = np.linspace(0, max(a.max() for a in acts.values()), 60)
    for k, a in acts.items():
        ax[0].hist(a.mean(1), bins=bins_mean, color=colors[k], alpha=0.6,
                   label=f"{k} (mean {a.mean():.2f})")
        ax[1].hist(a.ravel(), bins=bins_all, color=colors[k], alpha=0.6, label=k)
    ax[0].set_xlabel("mean hidden activation per test image")
    ax[0].set_ylabel("count")
    ax[0].set_title("(a) mean activations")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("hidden activation")
    ax[1].set_title("(b) all activations")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figdir, "ae_activations.png"), dpi=150)
    print("saved figures to", args.figdir)


if __name__ == "__main__":
    main()
