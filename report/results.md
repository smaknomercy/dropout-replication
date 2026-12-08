# Results

Paper: Srivastava et al. (2014). "–" means the paper gives no number.

## Table 9: MNIST, 784-1024-1024-2048-10 (CPU)

Test error, %, at the epoch with the best validation error, mean ± std over seeds.
1000 epochs (500k updates, the paper uses 1M), momentum 0.95, constant lr picked on validation.
Run `python exp_cpu/table9_summary.py` to rebuild.

| Method | Paper | Ours (val) | Ours (test) | Seeds |
|---|---|---|---|---|
| L2 | 1.62 | 1.40 | 1.35 ± 0.01 | 3 |
| Max-norm | 1.35 | 1.56 | 1.43 ± 0.17 | 3 |
| Dropout + L2 | 1.25 | 1.32 | 1.42 | 1 |
| Dropout + max-norm | 1.05 | 1.27 | 1.34 ± 0.05 | 3 |

- Dropout + max-norm has the lowest validation error for every seed (1.25–1.28 vs 1.39–1.42 for L2), which matches the paper.
- On the test set the gap mostly disappears: 1.34 vs 1.35. With 10k test images one standard error is about 0.11%, so the methods are within noise of each other on test.
- Our L2 baseline is much stronger than in the paper (1.35 vs 1.62), our dropout nets are weaker (1.34 vs 1.05).
- Likely reasons: dropout nets were still improving late (best epochs 660–945 of 1000), so they need the full 1M updates; lr ≥ 0.1 made the dropout nets collapse to chance, so they got lr 0.03 with no lr decay or momentum schedule, while the paper recommends a 10–100× larger lr for dropout. The long runs below confirm this.
- Max-norm without dropout is noisy across seeds (1.27–1.61), lr 0.1 is probably too high for it.

### Long runs: 2000 epochs, lr decay (Colab T4)

Same net, 2000 epochs (1M updates, as in the paper), seed 0 only. lr decay multiplies the lr by 0.998 after every epoch (0.03 → 0.0005).
Run `./exp_cpu/table9_long.sh`, then `python exp_cpu/table9_summary.py results/table9_long`.

| Method | Paper | Best epoch | Ours (val) | Ours (test) |
|---|---|---|---|---|
| Dropout + max-norm, lr decay | 1.05 | 780 | 1.11 | 1.04 |
| Dropout + max-norm, constant lr | 1.05 | 1090 | 1.20 | 1.40 |
| L2, lr decay | 1.62 | 350 | 1.57 | 1.57 |

- With lr decay and 1M updates dropout + max-norm reaches the paper's number: 1.04 vs 1.05. By the end of training the test error is 0.98.
- With a constant lr the same net stays at about 1.4 even after 2000 epochs, so the lr decay is what makes the difference, not just the length.
- L2 does not gain from longer training: it fits the training set by epoch 20 and overfits after epoch ~350. Its best result is still the 1.35 from the 1000-epoch runs.
- So the paper's Table 9 ranking (dropout + max-norm best, about 0.3 points below L2) holds once the dropout net is trained the way it needs. One seed, so the 1.04 has an uncertainty of about ±0.1 (`report/figures/table9_long.png`).

## Table 4: CIFAR-10 (GPU)

Conv 96-128-256 (5×5, max-pool 3×3/2), FC 2048-2048, GCN + ZCA, max-norm 4, momentum 0.95.
lr picked per variant with a short sweep (`results/cifar_lr_sweep`), then 3 seeds × 100 epochs.
Test error, %, at the epoch with the best validation error.

| Model | Paper | Ours (val) | Ours (test) |
|---|---|---|---|
| Conv net + max pooling | 15.60 | 18.47 | 19.15 ± 0.77 |
| + dropout in FC layers | 14.32 | 18.01 | 18.78 ± 0.25 |
| + dropout in all layers | 12.61 | 14.58 | 15.43 ± 0.20 |

- Same order as in the paper.
- Dropout in all layers cuts the error by 19.5% relative to no dropout, the paper gets 19.2%.
- Dropout only in the FC layers helps much less than in the paper (0.4 vs 1.3 points).
- Absolute errors are about 3 points higher, we train for 100 epochs only.

## MC dropout on CIFAR-10 (extension, GPU)

Not part of the paper (Gal & Ghahramani, 2016). Nets from Table 4, T = 20 stochastic passes, SVHN test set as out-of-distribution data. Mean over 3 seeds (`results/mc_dropout`, `report/figures/mc_dropout_cifar.png`).

| | Dropout in all layers | Dropout in FC only |
|---|---|---|
| Test error, weight scaling, % | 15.75 | 18.56 |
| Test error, MC (T = 20), % | 15.76 | 18.58 |
| AUROC errors vs correct, plain entropy | 0.88 | 0.86 |
| AUROC errors vs correct, MC entropy | 0.87 | 0.86 |
| AUROC SVHN vs CIFAR, plain entropy | 0.73 | 0.73 |
| AUROC SVHN vs CIFAR, MC mutual information | 0.72 | 0.75 |

- MC averaging does not change accuracy.
- Uncertainty is meaningful: entropy is about 3× higher on wrong predictions than on correct ones, and higher on SVHN than on CIFAR.
- But MC dropout is not clearly better than the entropy of a single deterministic pass. It only helps a little for OOD detection in the FC-only net.

## Fig. 9: choosing p (GPU)

MNIST, hidden-layer dropout only (no input dropout), max-norm 2, momentum 0.95, 100 epochs, 3 seeds.
lr picked separately for every p with a 20-epoch sweep over {0.001, 0.003, 0.01, 0.03} on seed 0 and reused for seeds 1 and 2, because p = 0.1 collapses to chance with lr 0.03.
Test error, %, at the epoch with the best validation error, mean ± std (`report/figures/p_sweep.png`, `results/p_sweep/summary.csv`).

| p | (a) n fixed: lr | train, % | test, % | (b) pn fixed: widths | lr | train, % | test, % |
|---|---|---|---|---|---|---|---|
| 0.1 | 0.003 | 3.00 | 4.18 ± 0.08 | 2560-2560-5120 | 0.003 | 1.63 | 2.97 ± 0.07 |
| 0.3 | 0.01 | 0.03 | 1.42 ± 0.08 | 853-853-1707 | 0.01 | 0.14 | 1.58 ± 0.02 |
| 0.5 | 0.01 | 0.00 | 1.37 ± 0.03 | 512-512-1024 | 0.03 | 0.20 | 1.77 ± 0.12 |
| 0.7 | 0.01 | 0.00 | 1.49 ± 0.01 | 366-366-731 | 0.01 | 0.00 | 1.48 ± 0.03 |
| 0.9 | 0.03 | 0.00 | 1.38 ± 0.04 | 284-284-569 | 0.01 | 0.01 | 1.67 ± 0.08 |

- (a) With n fixed, small p underfits: at p = 0.1 even the train error is 3.0%. For p from 0.3 to 0.9 the test error stays within about 0.1 points, a flat region like in the paper.
- (b) Keeping pn fixed makes the p = 0.1 net wider and brings its test error down from 4.18% to 2.97% (paper: 2.7% to 1.7%).
- We don't claim a best p on the plateau. The small bumps there seem to follow the lr rather than p: in (a) p = 0.7 is worse on all seeds but got lr 0.01 while p = 0.9 got 0.03; in (b) p = 0.5 is the only one with lr 0.03 and the only one that doesn't fit the train set.
- The p = 0.1 nets were still improving at epoch 100, so they are probably undertrained.

## Table 10: Bernoulli vs Gaussian dropout (GPU)

Gaussian dropout multiplies activations by N(1, σ²), σ² = (1 − p)/p, which has the same variance as Bernoulli dropout with the same p. Same lr and settings as the Bernoulli nets.
MNIST: 784-1024-1024-10, input 0.8 / hidden 0.5, max-norm 2, lr 0.03, 300 epochs, 5 seeds. CIFAR-10: the "all layers" net from Table 4, 3 seeds (Bernoulli runs are the Table 4 ones).
Test error, %, at the epoch with the best validation error, mean ± std (`results/gaussian_mnist/summary.csv`).

| | Paper, Bernoulli | Paper, Gaussian | Ours, Bernoulli | Ours, Gaussian |
|---|---|---|---|---|
| MNIST | 1.08 ± 0.04 | 0.95 ± 0.04 | 1.33 ± 0.09 | 1.35 ± 0.06 |
| CIFAR-10 | 12.6 ± 0.1 | 12.5 ± 0.1 | 15.43 ± 0.20 | 15.59 ± 0.39 |

- Not reproduced: in our runs Gaussian dropout is as good as Bernoulli, not better. Both differences are well within the seed-to-seed spread.
- On CIFAR-10 the paper's own gap (0.1) is the size of its error bars, so it's not surprising we don't see it.
- On MNIST our nets are again weaker than the paper's (1.33 vs 1.08 for Bernoulli), trained for 300 epochs only; the paper's 0.13 gap might need longer training to show up.

## Fig. 10: training set size (CPU)

784-1024-1024-2048-10, max-norm 2 for both nets, dropout 0.8 input / 0.5 hidden, 30k updates for every size, 3 seeds (each seed is also a different random training subset).
Test error, %, at the epoch with the best validation error, mean ± std (`report/figures/data_size.png`, `results/data_size/summary.csv`).

| Train size | 100 | 500 | 1K | 5K | 10K | 50K |
|---|---|---|---|---|---|---|
| No dropout | 37.6 ± 3.5 | 12.8 ± 1.1 | 9.01 ± 0.29 | 4.05 ± 0.13 | 2.89 ± 0.07 | 1.74 ± 0.17 |
| Dropout | 24.0 ± 0.8 | 8.32 ± 0.82 | 6.25 ± 0.40 | 3.23 ± 0.21 | 2.49 ± 0.11 | 1.56 ± 0.07 |
| Gain, points | 13.6 ± 3.8 | 4.5 ± 0.8 | 2.8 ± 0.2 | 0.8 ± 0.1 | 0.4 ± 0.0 | 0.2 ± 0.2 |
| Gain, relative | 36% | 35% | 31% | 20% | 14% | 11% |

- Dropout helps for every size, and the relative gain goes down as the training set grows, which matches the paper for sizes above 1K.
- Not reproduced: the paper sees no gain for the smallest sets (100 and 500), we get the biggest gain there, and it holds on all 3 seeds / subsets.
- Possible reasons: we use input dropout (0.8), which works like data augmentation and should matter most for tiny sets; both nets are early-stopped on a 10K validation set, which is much larger than the training set for n = 100 and 500. Without dropout the n = 100 result also depends a lot on the subset (std 3.5), with dropout much less (0.8).

## Fig. 11: Monte Carlo vs weight scaling (CPU)

Dropout + max-norm net from Table 9 (seed 0, after 1000 epochs), 5 repeats per k (`report/figures/mc_vs_scaling.png`).

| k | 1 | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| MC test error, % | 2.69 | 2.01 | 1.63 | 1.47 | 1.38 | 1.34 | 1.33 |

Weight scaling: 1.38%. Monte Carlo averaging catches up with weight scaling at k ≈ 20 and is slightly better after that (1.33% at k = 100). The paper reports the same picture with the crossing around k ≈ 50.

## Figs 7-8: autoencoder features and sparsity (CPU)

One hidden layer of 256 ReLUs, Adam, 50 epochs (`report/figures/ae_filters.png`, `ae_activations.png`).

| | Paper | Ours |
|---|---|---|
| Mean hidden activation, no dropout | ≈ 2.0 | 2.08 |
| Mean hidden activation, dropout p = 0.5 | ≈ 0.7 | 0.53 |
| Fraction of zero activations, no dropout | – | 0.09 |
| Fraction of zero activations, dropout | – | 0.58 |

Filters without dropout look like noise, with dropout they are local spots and strokes. A few units in both models are dead (never active), their filters stay at random init.

## Sec. 9.1: linear regression (CPU)

Synthetic data, n = 1000, d = 20, feature scales from 0.3 to 3, p = 0.5 (`report/figures/linreg.png`).

- Monte Carlo average of the loss over k masks converges to the closed form roughly as 1/√k (0.09% error at k = 1000).
- SGD with real dropout masks ends up within 0.5% of the minimizer of the closed form.
- p·w from the closed form equals ridge with λⱼ = (1 − p)/p · (XᵀX)ⱼⱼ exactly.
- Dropout shrinks every weight by about p regardless of feature scale, a single-λ ridge shrinks small-scale features much more.

## Deviations from the paper

- Inverted dropout instead of scaling weights by p at test time (equivalent).
- Learning rates are not given in the paper, we picked them on the validation set (`results/lr_sweep`, 200 epochs, one seed). Dropout nets diverged for lr ≥ 0.1, so all of them use 0.03.
- Table 9: 500k updates instead of 1M and a constant lr in the main runs (the long runs use 1M updates and lr decay, one seed), only 4 of the 6 methods (no L1, no KL-sparsity).
- Autoencoder: optimizer and number of epochs are not given in the paper, we used Adam for 50 epochs.
- Fig. 9: lr tuned per p (on seed 0), 100 epochs, 3 seeds, 5 values of p instead of 9.
- Table 10: 300 epochs on MNIST, lr not re-tuned for Gaussian dropout.
- Fig. 11: the paper doesn't say which net it used, we used the dropout + max-norm net from Table 9.
