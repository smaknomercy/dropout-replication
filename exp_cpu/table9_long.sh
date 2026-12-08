#!/bin/bash
# Table 9, long runs: 2000 epochs (1M updates, as in the paper), seed 0.
# Checks whether lr decay and the full 1M updates close the gap to the paper.
# We ran the three runs in parallel on a Colab T4 (~2 h); on CPU it takes much longer.
# Resumes from checkpoints/table9_long if a run was interrupted.
set -e
OUT=results/table9_long
CKPT=checkpoints/table9_long
mkdir -p $CKPT

ARCH="784 1024 1024 2048 10"
COMMON="--sizes $ARCH --momentum 0.95 --epochs 2000 --eval-every 10 --ckpt-every 50 --seed 0 --out $OUT"
DROP="--dropout-in 0.8 --dropout-hidden 0.5 --max-norm 2 --lr 0.03"

run() {
  name=$1; shift
  echo "=== $name ==="
  python -m common.train $COMMON "$@" --name $name --ckpt $CKPT/$name.pt
}

run dropout_maxnorm_decay_s0 $DROP --lr-decay 0.998
run dropout_maxnorm_const_s0 $DROP
run l2_decay_s0 --l2 1e-4 --lr 0.03 --lr-decay 0.998

echo "done in $((SECONDS / 60))m"
