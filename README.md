# Dropout replication

Replication of Srivastava et al. (2014), "Dropout: A Simple Way to Prevent Neural
Networks from Overfitting" (JMLR 15), for the AI Fundamentals course at NaUKMA.
Yaroslav (MNIST, CPU) and Oleh (CIFAR-10 and the larger MLPs, GPU).

Full numbers and discussion: [`report/results.md`](report/results.md). All tables and plots straight from the logs: [`results.ipynb`](results.ipynb).

## Results

Test error, %, at the epoch with the best validation error, mean over seeds.

| Experiment | Paper | Ours | Reproduced |
|---|---|---|---|
| Table 9, MNIST: L2 → dropout + max-norm | 1.62 → 1.05 | 1.35 → 1.04 (lr decay, 1M updates, 1 seed) | yes |
| Table 4, CIFAR-10: no dropout → FC only → all layers | 15.60 → 14.32 → 12.61 | 19.15 → 18.78 → 15.43 | yes |
| Fig. 9, choosing p: plateau, wider nets for small p | plateau 0.4–0.8 | plateau 0.3–0.9 | yes |
| Fig. 10, training set size: gain at 100 examples | none | 37.6 → 24.0 | no |
| Fig. 11, averaging k sampled nets ≈ weight scaling | k ≈ 50 | k ≈ 20 | yes |
| Figs 7–8, autoencoder: mean activation | 2.0 → 0.7 | 2.08 → 0.53 | yes |
| Sec. 9.1, linear regression = ridge | formula | exact match | yes |
| Table 10, Bernoulli → Gaussian (MNIST) | 1.08 → 0.95 | 1.33 → 1.35 | no |

Extension: MC dropout on CIFAR-10 (`exp_gpu/mc_dropout.py`).

## Figures

<p>
<img src="report/figures/table4.png" width="49%" alt="Table 4: CIFAR-10 test error, paper vs ours">
<img src="report/figures/table9.png" width="49%" alt="Table 9: MNIST test error, paper vs ours">
</p>

Table 9 above is 1000 epochs with a constant lr. With 2000 epochs and lr decay dropout + max-norm reaches the paper's 1.05:

<img src="report/figures/table9_long.png" width="80%" alt="Table 9 long runs: test error over 2000 epochs with and without lr decay">

Fig. 9, choosing p: small p underfits, a wider net fixes it.

<img src="report/figures/p_sweep.png" width="80%" alt="Fig. 9: train and test error vs retention probability p">

<p>
<img src="report/figures/data_size.png" width="49%" alt="Fig. 10: test error vs training set size, with and without dropout">
<img src="report/figures/mc_vs_scaling.png" width="49%" alt="Fig. 11: averaging k sampled nets vs weight scaling">
</p>

Figs 7–8, autoencoder: filters without and with dropout.

<img src="report/figures/ae_filters.png" width="80%" alt="Figs 7-8: autoencoder filters without and with dropout">

Sec. 9.1, linear regression: dropout matches the closed form and acts as a scale-aware ridge.

<img src="report/figures/linreg.png" width="80%" alt="Sec. 9.1: Monte Carlo loss vs closed form, and shrinkage vs feature scale">

## Layout

- `common/` – data (MNIST, CIFAR-10 with GCN + ZCA), models (MLP, ConvNet, Gaussian dropout), max-norm, training loop with checkpoints
- `exp_cpu/` – MNIST experiments: Table 9, Figs 7–8, 10, 11, Sec. 9.1
- `exp_gpu/` – CIFAR-10 and the larger MLPs: Table 4, Fig. 9, Table 10, MC dropout
- `results/` – CSV logs and a JSON config for every run
- `report/` – `results.md` and the figures
- `results.ipynb` – every table and plot rebuilt from `results/`, runs in seconds on CPU

## Setup

    pip install -r requirements.txt

For GPU, install torch with the CUDA build from pytorch.org first.
All scripts run from the repo root; datasets are downloaded to `data/`.

## Reproducing

| Experiment | Command | Output |
|---|---|---|
| lr sweep for Table 9 | `./exp_cpu/lr_sweep.sh` | `results/lr_sweep` |
| Table 9 | `./exp_cpu/table9.sh`, then `python exp_cpu/table9_summary.py` | `results/table9` |
| Table 9, long runs with lr decay | `./exp_cpu/table9_long.sh`, then `python exp_cpu/table9_summary.py results/table9_long` | `results/table9_long` |
| Fig. 10 | `SEEDS="0 1 2" ./exp_cpu/data_size.sh`, then `python exp_cpu/plot_data_size.py` | `results/data_size` |
| Fig. 11 (needs the Table 9 checkpoints) | `python -m exp_cpu.mc_vs_scaling` | `results/mc_vs_scaling` |
| Figs 7–8 | `python -m exp_cpu.autoencoder` | `results/autoencoder` |
| Sec. 9.1 | `python exp_cpu/linreg.py` | `results/linreg` |
| Table 4 | `python -m exp_gpu.table4` | `results/cifar`, `results/cifar_lr_sweep` |
| Fig. 9 | `SEED=0 ./exp_gpu/p_sweep.sh` (and 1, 2), then `python exp_gpu/plot_p_sweep.py` | `results/p_sweep` |
| Table 10 | `./exp_gpu/gaussian_mnist.sh`, `./exp_gpu/gaussian_cifar.sh`, then `python exp_gpu/table10.py` | `results/gaussian_mnist`, `results/cifar` |
| MC dropout (needs the Table 4 checkpoints) | `python -m exp_gpu.mc_dropout` | `results/mc_dropout` |

Single runs go through `python -m common.train` (MLP on MNIST) or `python -m exp_gpu.train_cifar`;
`--help` lists the flags. `--ckpt <file>` saves a checkpoint every 50 epochs and resumes from it.

## Conventions

- Dropout probabilities are retention probs (p = 0.5 hidden, 0.8 input), as in the paper.
- Inverted dropout (`nn.Dropout`), so no weight scaling at test time; this is equivalent to the paper's p·W.
- Max-norm is applied to the hidden layers (and conv filters) after every SGD step.
- The paper gives no learning rates, so we pick them on the validation set (10k MNIST, 5k CIFAR-10).
- Reported numbers are test error at the epoch with the best validation error.
