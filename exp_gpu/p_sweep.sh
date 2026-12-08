#!/bin/bash
# Fig. 9: effect of the retention prob p of hidden units (no input dropout), one seed per call (SEED).
# (a) n fixed: 784-2048-2048-2048-10.  (b) pn fixed: pn = 256, 256, 512, so width = pn / p.
# max-norm 2 and momentum 0.95 as in table9.sh. One lr does not fit all p
# (p = 0.1 collapses to 90% error with lr 0.03), so lr is picked per run by val error
# after a short run on seed LR_SEED (other seeds reuse that lr, no new sweep).
# Finished runs are skipped, so the script can be restarted.
set -e
LRS=${LRS:-"0.001 0.003 0.01 0.03"}
MAX_NORM=${MAX_NORM:-2}
SWEEP_EPOCHS=${SWEEP_EPOCHS:-20}
EPOCHS=${EPOCHS:-100}
SEED=${SEED:-0}
LR_SEED=${LR_SEED:-0}
OUT=results/p_sweep
SWEEP_OUT=results/p_sweep_lr
COMMON="--momentum 0.95 --max-norm $MAX_NORM"

run() {
  out=$1; name=$2; epochs=$3; shift 3
  if [ -f $out/$name.csv ] && [ "$(tail -1 $out/$name.csv | cut -d, -f1)" = "$epochs" ]; then
    echo "skip $name (done)"
  else
    echo "=== $name, $((SECONDS / 60))m passed ==="
    python -m common.train $COMMON --epochs $epochs --eval-every 5 --out $out --name $name "$@"
  fi
}

best_lr() {
  # lr with the lowest val error among $SWEEP_OUT/<prefix>_lr*.csv (diverged runs count as 100%)
  python - "$SWEEP_OUT" "$1" $LRS <<'PY'
import sys, pandas as pd
out, prefix, lrs = sys.argv[1], sys.argv[2], sys.argv[3:]
val = {lr: pd.read_csv(f"{out}/{prefix}_lr{lr}.csv").val_err.fillna(100).min() for lr in lrs}
print(min(val, key=val.get))
print(f"{prefix}: " + "  ".join(f"lr {k} -> {v:.2f}" for k, v in val.items()), file=sys.stderr)
PY
}

for p in 0.1 0.3 0.5 0.7 0.9; do
  w1=$(python -c "print(round(256 / $p))")
  w3=$(python -c "print(round(512 / $p))")
  for kind in fixed_n fixed_pn; do
    if [ $kind = fixed_n ]; then sizes="784 2048 2048 2048 10"; else sizes="784 $w1 $w1 $w3 10"; fi
    sweep=${kind}_p${p}_s$LR_SEED
    for lr in $LRS; do
      run $SWEEP_OUT ${sweep}_lr$lr $SWEEP_EPOCHS --sizes $sizes --dropout-hidden $p --lr $lr --seed $LR_SEED
    done
    lr=$(best_lr $sweep)
    run $OUT ${kind}_p${p}_s$SEED $EPOCHS --sizes $sizes --dropout-hidden $p --lr $lr --seed $SEED
  done
done

echo "done in $((SECONDS / 60))m"
