# Table 4 end to end: short lr sweep for each variant, then full runs with the best lr.
# If the best lr is at the edge of the grid, the grid is extended in that direction.
# Finished runs are skipped, so the script can be restarted after an interruption.
import argparse
import json
import math
import os
import subprocess
import sys
import time

import pandas as pd

LADDER = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]


def finished(out, name, epochs):
    path = os.path.join(out, name + ".csv")
    if not os.path.exists(path):
        return False
    df = pd.read_csv(path)
    if df.empty:
        return False
    return df.epoch.iloc[-1] >= epochs or not math.isfinite(df.train_loss.iloc[-1])


def run(out, name, epochs, extra):
    if finished(out, name, epochs):
        print(f"skip {name} (done)", flush=True)
        return
    print(f"=== {name}  [{time.strftime('%H:%M')}]", flush=True)
    cmd = [sys.executable, "-m", "exp_gpu.train_cifar", "--out", out, "--name", name,
           "--epochs", str(epochs), "--eval-every", "1"] + extra
    subprocess.run(cmd, check=True)


def best_val(out, name):
    df = pd.read_csv(os.path.join(out, name + ".csv"))
    v = df.val_err.min()
    return v if math.isfinite(v) and math.isfinite(df.train_loss.iloc[-1]) else float("inf")


def sweep(variant, args):
    idx = [LADDER.index(lr) for lr in args.lrs]
    lo, hi = min(idx), max(idx)
    results = {}
    for _ in range(args.max_extend + 1):
        for i in range(lo, hi + 1):
            lr = LADDER[i]
            if lr in results:
                continue
            name = f"{variant}_lr{lr:g}"
            run(args.sweep_out, name, args.sweep_epochs, ["--variant", variant, "--lr", str(lr)])
            results[lr] = best_val(args.sweep_out, name)
        best = min(results, key=results.get)
        b = LADDER.index(best)
        if b == lo and lo > 0:
            lo -= 1
            print(f"{variant}: best lr {best:g} at low edge, extending", flush=True)
        elif b == hi and hi < len(LADDER) - 1:
            hi += 1
            print(f"{variant}: best lr {best:g} at high edge, extending", flush=True)
        else:
            break
    at_edge = LADDER.index(best) in (lo, hi)
    print(f"{variant}: " + "  ".join(f"lr {k:g} -> {v:.2f}" for k, v in sorted(results.items()))
          + f"  => {best:g}" + ("  (still at edge!)" if at_edge else ""), flush=True)
    return best, {f"{k:g}": v for k, v in sorted(results.items())}, at_edge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["none", "fc", "all"])
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 3e-3, 1e-2, 3e-2])
    ap.add_argument("--max-extend", type=int, default=2)
    ap.add_argument("--sweep-epochs", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sweep-out", default="results/cifar_lr_sweep")
    ap.add_argument("--out", default="results/cifar")
    args = ap.parse_args()
    start = time.time()

    chosen = {}
    for v in args.variants:
        lr, vals, at_edge = sweep(v, args)
        chosen[v] = {"lr": lr, "sweep_best_val": vals, "at_edge": at_edge}
    os.makedirs(args.sweep_out, exist_ok=True)
    with open(os.path.join(args.sweep_out, "chosen_lr.json"), "w") as f:
        json.dump(chosen, f, indent=2)
    print(f"sweep done in {(time.time() - start) / 60:.0f}m: "
          + ", ".join(f"{v}={c['lr']:g}" for v, c in chosen.items()), flush=True)

    # seed-major order: if time runs out we still have every variant for seed 0
    for seed in args.seeds:
        for v in args.variants:
            run(args.out, f"{v}_s{seed}", args.epochs,
                ["--variant", v, "--lr", str(chosen[v]["lr"]), "--seed", str(seed), "--save"])

    print(f"all done in {(time.time() - start) / 60:.0f}m", flush=True)


if __name__ == "__main__":
    main()
