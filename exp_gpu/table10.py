# Table 10: Bernoulli vs Gaussian dropout. Test error at the epoch with the best val error,
# mean +- std over seeds. MNIST from results/gaussian_mnist, CIFAR-10 from results/cifar
# (all_s* = Bernoulli from Table 4, gaussian_all_s* = Gaussian).
import argparse
import glob
import os

import pandas as pd

PAPER = {("MNIST", "bernoulli"): "1.08 ± 0.04", ("MNIST", "gaussian"): "0.95 ± 0.04",
         ("CIFAR-10", "bernoulli"): "12.6 ± 0.1", ("CIFAR-10", "gaussian"): "12.5 ± 0.1"}


def test_at_best_val(path):
    df = pd.read_csv(path)
    return df.loc[df.val_err.idxmin()].test_err


def collect(dataset, method, pattern):
    errs = [test_at_best_val(p) for p in sorted(glob.glob(pattern))]
    s = pd.Series(errs, dtype=float)
    return {"dataset": dataset, "method": method, "paper": PAPER[(dataset, method)],
            "test_err": round(s.mean(), 3), "std": round(s.std(), 3), "n_seeds": len(s),
            "per_seed": " ".join(f"{e:.2f}" for e in errs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist", default="results/gaussian_mnist")
    ap.add_argument("--cifar", default="results/cifar")
    args = ap.parse_args()

    rows = [collect("MNIST", "bernoulli", os.path.join(args.mnist, "bernoulli_s*.csv")),
            collect("MNIST", "gaussian", os.path.join(args.mnist, "gaussian_s*.csv"))]
    if glob.glob(os.path.join(args.cifar, "gaussian_all_s*.csv")):
        rows += [collect("CIFAR-10", "bernoulli", os.path.join(args.cifar, "all_s*.csv")),
                 collect("CIFAR-10", "gaussian", os.path.join(args.cifar, "gaussian_all_s*.csv"))]
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.mnist, "summary.csv"), index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
