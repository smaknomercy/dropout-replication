import glob
import os
import sys

import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else "results"
rows = []
for path in sorted(glob.glob(os.path.join(out, "*.csv"))):
    df = pd.read_csv(path)
    best = df.loc[df.val_err.idxmin()]
    rows.append({
        "run": os.path.basename(path)[:-4],
        "best_val": best.val_err,
        "epoch": int(best.epoch),
        "test_at_best": best.test_err,
        "last_val": df.val_err.iloc[-1],
        "epochs_run": len(df),
    })
print(pd.DataFrame(rows).to_string(index=False))
