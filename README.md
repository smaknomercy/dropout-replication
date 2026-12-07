# Dropout replication

Replicating parts of Srivastava et al. (2014), "Dropout: A Simple Way to Prevent
Neural Networks from Overfitting", for the AI Fundamentals course at NaUKMA.

- `common/` – data loading, models, training loop, max-norm
- `exp_cpu/` – MNIST experiments (Table 9, Figs 7, 8, 10, 11, Sec. 9)
- `exp_gpu/` – CIFAR-10 and the larger MNIST runs (Table 4, Fig. 9, Table 10)
- `results/` – CSV logs
- `report/` – tables and figures for the write-up

## Setup

    pip install -r requirements.txt

For GPU, install torch with the CUDA build from pytorch.org first.
