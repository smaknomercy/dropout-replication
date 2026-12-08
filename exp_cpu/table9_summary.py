# Table 9: test error at the epoch with the best val error, mean +- std over seeds.
import glob
import os
import re
import sys

import pandas as pd

PAPER = {"l2": 1.62, "maxnorm": 1.35, "dropout_l2": 1.25, "dropout_maxnorm": 1.05}
NAMES = {"l2": "L2", "maxnorm": "Max-norm", "dropout_l2": "Dropout + L2",
         "dropout_maxnorm": "Dropout + max-norm"}
# long runs (results/table9_long): same methods with a constant or decaying lr
for m in ["l2", "dropout_maxnorm"]:
    for kind, label in [("const", "constant lr"), ("decay", "lr decay")]:
        PAPER[f"{m}_{kind}"] = PAPER[m]
        NAMES[f"{m}_{kind}"] = f"{NAMES[m]}, {label}"

out = sys.argv[1] if len(sys.argv) > 1 else "results/table9"  # or results/table9_long
rows = []
for path in sorted(glob.glob(os.path.join(out, "*_s*.csv"))):
    run = os.path.basename(path)[:-4]
    method, seed = re.match(r"(.+)_s(\d+)$", run).groups()
    df = pd.read_csv(path)
    best = df.loc[df.val_err.idxmin()]
    rows.append({"method": method, "seed": int(seed), "epoch": int(best.epoch),
                 "val": best.val_err, "test": best.test_err})
runs = pd.DataFrame(rows)
summary = runs.groupby("method").agg(
    val_mean=("val", "mean"), test_mean=("test", "mean"),
    test_std=("test", "std"), seeds=("seed", "count")).reset_index()
summary["paper"] = summary.method.map(PAPER)
summary = summary.sort_values("paper", ascending=False)
summary.round(3).to_csv(os.path.join(out, "summary.csv"), index=False)

print(runs.sort_values(["method", "seed"]).to_string(index=False))
print()
print("| Method | Paper | Ours (val) | Ours (test) | Seeds |")
print("|---|---|---|---|---|")
for r in summary.itertuples():
    std = f" ± {r.test_std:.2f}" if r.seeds > 1 else ""
    print(f"| {NAMES[r.method]} | {r.paper:.2f} | {r.val_mean:.2f} | {r.test_mean:.2f}{std} | {r.seeds} |")
