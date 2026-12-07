import torch
from torchvision import datasets

DATA_DIR = "data"


def load_mnist(data_dir=DATA_DIR, n_val=10000, n_train=None, seed=0):
    train = datasets.MNIST(data_dir, train=True, download=True)
    test = datasets.MNIST(data_dir, train=False, download=True)

    X = train.data.float().view(-1, 784) / 255.0
    y = train.targets
    X_test = test.data.float().view(-1, 784) / 255.0
    y_test = test.targets

    # val split is fixed, doesn't depend on the run seed
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    # random subset for the data size experiment (Fig. 10)
    if n_train is not None:
        g = torch.Generator().manual_seed(seed)
        train_idx = train_idx[torch.randperm(len(train_idx), generator=g)[:n_train]]

    return {
        "train": (X[train_idx], y[train_idx]),
        "val": (X[val_idx], y[val_idx]),
        "test": (X_test, y_test),
    }


def batches(X, y, batch_size, shuffle=True, generator=None):
    n = len(X)
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        j = idx[i:i + batch_size]
        yield X[j], y[j]


if __name__ == "__main__":
    d = load_mnist()
    for k, (X, y) in d.items():
        print(k, tuple(X.shape), tuple(y.shape))
    d = load_mnist(n_train=100, seed=1)
    print("subset", tuple(d["train"][0].shape), d["train"][1].bincount().tolist())