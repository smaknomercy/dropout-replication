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

| Model | Paper | Ours |
|---|---|---|
| Conv net + max pooling | 15.60 | – |
| + dropout in FC layers | 14.32 | – |
| + dropout in all layers | 12.61 | – |

## Fig. 9: choosing p (GPU)

– (`report/figures/p_sweep.png`)

## Fig. 10: training set size (CPU)

– (`report/figures/data_size.png`)

## Fig. 11: Monte Carlo vs weight scaling (CPU)

– (`report/figures/mc_vs_scaling.png`)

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
