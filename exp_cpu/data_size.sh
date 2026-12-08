#!/bin/bash
# Fig. 10: dropout vs no dropout for different training set sizes.
# Same number of weight updates for every size, so small sets get many epochs.
# Both nets use max-norm, so the only difference is dropout.
# The seed also picks a different random subset of the training set.
set -e
LR=${LR:-0.1}            # max-norm, from lr sweep
DROP_LR=${DROP_LR:-0.03}  # dropout + max-norm, from lr sweep
SEEDS=${SEEDS:-0}

OUT=results/data_size
UPDATES=${UPDATES:-30000}
ARCH="784 1024 1024 2048 10"

for seed in $SEEDS; do
  for n in 100 500 1000 5000 10000 50000; do
    epochs=$(( UPDATES * 100 / n ))
    every=$(( epochs / 50 > 0 ? epochs / 50 : 1 ))
    echo "=== seed $seed, n=$n: $epochs epochs, $((SECONDS / 60))m passed ==="
    common="--sizes $ARCH --momentum 0.95 --max-norm 2 --n-train $n --epochs $epochs --eval-every $every --seed $seed --out $OUT"
    python -m common.train $common --lr $LR --name nodrop_n${n}_s$seed
    python -m common.train $common --lr $DROP_LR --dropout-in 0.8 --dropout-hidden 0.5 --name drop_n${n}_s$seed
  done
done
