import os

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


def _gcn(X, eps=1e-8):
    # global contrast normalization, separately for each image and channel
    X = X - X.mean(dim=(2, 3), keepdim=True)
    return X / X.std(dim=(2, 3), keepdim=True).clamp(min=eps)


def _zca(X, eps):
    # X: (n, d) float64. returns mean and whitening matrix W, so (X - mean) @ W is white
    mean = X.mean(0)
    Xc = X - mean
    cov = Xc.T @ Xc / len(X)
    S, U = torch.linalg.eigh(cov)
    W = U @ torch.diag(1.0 / torch.sqrt(S.clamp(min=0) + eps)) @ U.T
    return mean.float(), W.float()


def _zca_path(data_dir, n_val, zca_eps):
    return os.path.join(data_dir, f"cifar10_zca_val{n_val}_eps{zca_eps:g}.pt")


def _whiten(X, zca):
    return ((X.reshape(len(X), -1) - zca["mean"]) @ zca["W"]).reshape(X.shape)


def preprocess_like_cifar10(X, data_dir=DATA_DIR, n_val=5000, zca_eps=1e-2):
    # X: uint8 images (n, 3, 32, 32), e.g. SVHN for OOD tests. Same GCN + the CIFAR-10 ZCA
    zca = torch.load(_zca_path(data_dir, n_val, zca_eps))
    return _whiten(_gcn(torch.as_tensor(X).float() / 255.0), zca)


def load_cifar10(data_dir=DATA_DIR, n_val=5000, zca_eps=1e-2):
    train = datasets.CIFAR10(data_dir, train=True, download=True)
    test = datasets.CIFAR10(data_dir, train=False, download=True)

    def to_tensor(ds):
        X = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float() / 255.0
        return _gcn(X), torch.tensor(ds.targets)

    X, y = to_tensor(train)
    X_test, y_test = to_tensor(test)

    # fixed val split (seed 0), same for every run
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    # ZCA is fit on the 45k train part only and cached
    cache = _zca_path(data_dir, n_val, zca_eps)
    if os.path.exists(cache):
        zca = torch.load(cache)
    else:
        mean, W = _zca(X[train_idx].reshape(len(train_idx), -1).double(), zca_eps)
        zca = {"mean": mean, "W": W}
        torch.save(zca, cache)

    return {
        "train": (_whiten(X[train_idx], zca), y[train_idx]),
        "val": (_whiten(X[val_idx], zca), y[val_idx]),
        "test": (_whiten(X_test, zca), y_test),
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
    d = load_cifar10()
    for k, (X, y) in d.items():
        print("cifar", k, tuple(X.shape), tuple(y.shape))