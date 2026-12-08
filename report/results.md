# Results

Paper: Srivastava et al. (2014). "–" means not done yet.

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
- Likely reasons: dropout nets were still improving late (best epochs 660–945 of 1000), so they need the full 1M updates; lr ≥ 0.1 made the dropout nets collapse to chance, so they got lr 0.03 with no lr decay or momentum schedule, while the paper recommends a 10–100× larger lr for dropout.
- Max-norm without dropout is noisy across seeds (1.27–1.61), lr 0.1 is probably too high for it.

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
- Dropout in all layers cuts the error by 19.4% relative to no dropout, the paper gets 19.2%.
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

– (`report/figures/p_sweep.png`)

## Fig. 10: training set size (CPU)

– (`report/figures/data_size.png`)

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
- Table 9: 500k updates instead of 1M, only 4 of the 6 methods (no L1, no KL-sparsity).
- Autoencoder: optimizer and number of epochs are not given in the paper, we used Adam for 50 epochs.
- Fig. 11: the paper doesn't say which net it used, we used the dropout + max-norm net from Table 9.
