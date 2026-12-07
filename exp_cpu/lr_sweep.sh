#!/bin/bash
# short runs to pick lr for each method in Table 9 (1 seed)
set -e
OUT=results/lr_sweep
EPOCHS=${EPOCHS:-200}
ARCH="784 1024 1024 2048 10"
COMMON="--sizes $ARCH --momentum 0.95 --epochs $EPOCHS --out $OUT"
DROP="--dropout-in 0.8 --dropout-hidden 0.5"

TOTAL=16
DONE=0
run() {
  if [ $DONE -gt 0 ]; then
    left=$(( SECONDS / DONE * (TOTAL - DONE) / 60 ))
    echo "=== run $((DONE + 1))/$TOTAL, $((SECONDS / 60))m passed, ~${left}m left ==="
  else
    echo "=== run 1/$TOTAL ==="
  fi
  python -m common.train $COMMON "$@"
  DONE=$((DONE + 1))
}

for lr in 0.003 0.01 0.03 0.1; do
  run --l2 1e-4 --lr $lr --name l2_lr$lr
  run --max-norm 2 --lr $lr --name maxnorm_lr$lr
done

# dropout nets need a larger lr (paper, appendix A)
for lr in 0.03 0.1 0.3 1.0; do
  run $DROP --l2 1e-4 --lr $lr --name dropout_l2_lr$lr
  run $DROP --max-norm 2 --lr $lr --name dropout_maxnorm_lr$lr
done

echo "done in $((SECONDS / 60))m"
