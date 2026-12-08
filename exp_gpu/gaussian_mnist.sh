#!/bin/bash
# Table 10, MNIST: Bernoulli vs Gaussian dropout, 5 seeds, runs in parallel
OUT=${OUT:-results/gaussian_mnist}
EPOCHS=${EPOCHS:-300}
JOBS=${JOBS:-5}
LOGS=${LOGS:-/tmp/gaussian_logs}
mkdir -p $LOGS
COMMON="--sizes 784 1024 1024 10 --dropout-in 0.8 --dropout-hidden 0.5 --max-norm 2 \
  --momentum 0.95 --lr 0.03 --epochs $EPOCHS --eval-every 5 --out $OUT"

for seed in 0 1 2 3 4; do
  echo "--seed $seed --name bernoulli_s$seed"
  echo "--seed $seed --name gaussian_s$seed --gaussian"
done | xargs -P $JOBS -I{} sh -c "python -m common.train $COMMON {} > $LOGS/\$(echo '{}' | awk '{print \$4}').log 2>&1"
echo done
