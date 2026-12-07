# Sec. 9.1: dropout on the inputs of linear regression.
# Expected loss = ||y - pXw||^2 + p(1-p) ||Gamma w||^2, Gamma = diag(X^T X)^(1/2),
# i.e. ridge on p*w with a per-feature penalty that grows with feature scale.
import argparse
import csv
import os

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_data(rng, n=1000, d=20, noise=0.5):
    scales = np.logspace(-0.5, 0.5, d)
    X = rng.normal(size=(n, d)) * scales
    # keep true weights away from 0 so the ratio to OLS in panel (b) is stable
    w_true = rng.choice([-1, 1], size=d) * rng.uniform(0.5, 1.5, size=d)
    y = X @ w_true + noise * rng.normal(size=n)
    return X, y, scales


def loss_mc(X, y, w, p, k, rng):
    total = 0.0
    for _ in range(k):
        r = y - (X * (rng.random(X.shape) < p)) @ w
        total += r @ r
    return total / k


def loss_formula(X, y, w, p):
    r = y - p * X @ w
    return r @ r + p * (1 - p) * ((X ** 2).sum(0) * w ** 2).sum()


def solve_formula(X, y, p):
    D = np.diag((X ** 2).sum(0))
    return np.linalg.solve(p ** 2 * X.T @ X + p * (1 - p) * D, p * X.T @ y)


def sgd_dropout(X, y, p, rng, steps=50000, batch=100, lr=0.01):
    n, d = X.shape
    w = np.zeros(d)
    w_avg = np.zeros(d)
    for t in range(steps):
        idx = rng.integers(0, n, batch)
        Xb = X[idx] * (rng.random((batch, d)) < p)
        w += lr * 2 * Xb.T @ (y[idx] - Xb @ w) / batch
        if t >= steps // 2:
            w_avg += w / (steps - steps // 2)
    return w_avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/linreg")
    ap.add_argument("--fig", default="report/figures/linreg.png")
    args = ap.parse_args()
    p = args.p
    rng = np.random.default_rng(args.seed)
    X, y, scales = make_data(rng)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.dirname(args.fig) or ".", exist_ok=True)

    # 1. Monte Carlo over masks vs closed form, for a random w
    # error of the MC estimate should go down roughly as 1/sqrt(k)
    w = rng.normal(size=X.shape[1])
    exact = loss_formula(X, y, w, p)
    ks = [1, 3, 10, 30, 100, 300, 1000]
    reps = 20
    errs = []
    for k in ks:
        e = [(loss_mc(X, y, w, p, k, rng) - exact) / exact for _ in range(reps)]
        errs.append(np.sqrt(np.mean(np.square(e))))
    print(f"formula: {exact:.1f}")
    for k, e in zip(ks, errs):
        print(f"k={k:5d}  rms rel err {e:.5f}")
    with open(os.path.join(args.out, "mc_loss.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["k", "rms_rel_err"])
        wr.writerows([k, round(e, 6)] for k, e in zip(ks, errs))

    # 2. minimizer of the formula vs plain SGD with dropout masks
    w_formula = solve_formula(X, y, p)
    w_sgd = sgd_dropout(X, y, p, rng)
    w_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    rel = np.linalg.norm(w_sgd - w_formula) / np.linalg.norm(w_formula)
    print(f"||w_sgd - w_formula|| / ||w_formula|| = {rel:.4f}")

    lam = (1 - p) / p * (X ** 2).sum(0)
    w_ridge = np.linalg.solve(X.T @ X + np.diag(lam), X.T @ y)
    print(f"max |p*w_formula - ridge(lambda_j)| = {np.abs(p * w_formula - w_ridge).max():.2e}")

    # plain ridge with one lambda, same total penalty, for comparison
    w_plain = np.linalg.solve(X.T @ X + lam.mean() * np.eye(len(lam)), X.T @ y)

    # test-time weights are p*w; shrinkage = effective weight / OLS weight
    shrink_formula = p * w_formula / w_ols
    shrink_sgd = p * w_sgd / w_ols
    shrink_plain = w_plain / w_ols
    with open(os.path.join(args.out, "weights.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["scale", "w_ols", "w_formula", "w_sgd", "w_plain_ridge"])
        for row in zip(scales, w_ols, w_formula, w_sgd, w_plain):
            wr.writerow([round(v, 5) for v in row])

    blue, orange, aqua, grey = "#257de0", "#f47230", "#00b894", "#8a8a8a"
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))

    ks_arr = np.array(ks)
    ax[0].plot(ks, errs, "o-", color=blue, lw=2, ms=6, label="Monte Carlo estimate")
    ax[0].plot(ks, errs[0] / np.sqrt(ks_arr), color=grey, lw=1, ls="--", label="$1/\\sqrt{k}$")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("number of dropout masks k")
    ax[0].set_ylabel("rms relative error vs formula")
    ax[0].set_title("(a) MC loss converges to the formula")
    ax[0].legend(frameon=False)

    ax[1].plot(scales, shrink_formula, "-", color=blue, lw=2, label="dropout, closed form")
    ax[1].plot(scales, shrink_sgd, "o", color=orange, ms=6, label="dropout, SGD")
    ax[1].plot(scales, shrink_plain, "s", color=aqua, ms=6, label="ridge, one $\\lambda$")
    ax[1].axhline(p, color=grey, lw=1, ls="--")
    ax[1].set_xscale("log")
    ax[1].set_xticks([0.3, 0.5, 1, 2, 3])
    ax[1].xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_xlabel("feature scale")
    ax[1].set_ylabel("effective weight / OLS weight")
    ax[1].set_title(f"(b) shrinkage, p = {p}")
    ax[1].legend(frameon=False)

    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.fig, dpi=150)
    print("saved", args.fig)


if __name__ == "__main__":
    main()
