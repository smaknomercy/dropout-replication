#!/bin/bash
# short runs to pick lr for each method in Table 9 (1 seed)
set -e
OUT=results/lr_sweep
EPOCHS=${EPOCHS:-200}
ARCH="784 1024 1024 2048 10"
COMMON="--sizes $ARCH --momentum 0.95 --epochs $EPOCHS --out $OUT"
DROP="--dropout-in 0.8 --dropout-hidden 0.5"

for lr in 0.003 0.01 0.03 0.1; do
  python -m common.train $COMMON --l2 1e-4 --lr $lr --name l2_lr$lr
  python -m common.train $COMMON --max-norm 2 --lr $lr --name maxnorm_lr$lr
done

# dropout nets need a larger lr (paper, appendix A)
for lr in 0.03 0.1 0.3 1.0; do
  python -m common.train $COMMON $DROP --l2 1e-4 --lr $lr --name dropout_l2_lr$lr
  python -m common.train $COMMON $DROP --max-norm 2 --lr $lr --name dropout_maxnorm_lr$lr
done
