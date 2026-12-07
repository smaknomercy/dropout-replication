#!/bin/bash
# Table 9: MNIST regularizers, 784-1024-1024-2048-10, 3 seeds.
# lr values come from lr_sweep (results/lr_sweep).
set -e
L2_LR=${L2_LR:?set from lr sweep}
MAXNORM_LR=${MAXNORM_LR:?set from lr sweep}
DROP_MAXNORM_LR=${DROP_MAXNORM_LR:?set from lr sweep}
DROP_L2_LR=${DROP_L2_LR:?set from lr sweep}

OUT=results/table9
EPOCHS=${EPOCHS:-1000}
ARCH="784 1024 1024 2048 10"
COMMON="--sizes $ARCH --momentum 0.95 --epochs $EPOCHS --eval-every 5 --out $OUT"
DROP="--dropout-in 0.8 --dropout-hidden 0.5"

TOTAL=10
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

# seed loop outside, so every method has at least one seed if the night is too short
for seed in 0 1 2; do
  run $DROP --max-norm 2 --lr $DROP_MAXNORM_LR --seed $seed --name dropout_maxnorm_s$seed --save
  run --max-norm 2 --lr $MAXNORM_LR --seed $seed --name maxnorm_s$seed
  run --l2 1e-4 --lr $L2_LR --seed $seed --name l2_s$seed
done
run $DROP --l2 1e-4 --lr $DROP_L2_LR --seed 0 --name dropout_l2_s0

echo "done in $((SECONDS / 60))m"
