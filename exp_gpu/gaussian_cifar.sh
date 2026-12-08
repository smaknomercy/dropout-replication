#!/bin/bash
# Table 10, CIFAR-10: Gaussian dropout with the Table 4 "all" config, 3 seeds, one after another
# (one run already keeps the GPU at ~95%). Bernoulli runs are results/cifar/all_s*.
set -e
for seed in 0 1 2; do
  name=gaussian_all_s$seed
  if [ -f results/cifar/$name.csv ] && [ "$(tail -1 results/cifar/$name.csv | cut -d, -f1)" = "100" ]; then
    echo "skip $name (done)"; continue
  fi
  python -m exp_gpu.train_cifar --variant all --gaussian --lr 0.003 --max-norm 4 --momentum 0.95 \
    --epochs 100 --seed $seed --name $name --out results/cifar --save
done
echo done
