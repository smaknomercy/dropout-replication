import torch
import torch.nn as nn


class GaussianDropout(nn.Module):
    # multiplicative N(1, (1-p)/p) noise, same variance as Bernoulli dropout with retention p
    def __init__(self, p):
        super().__init__()
        self.sigma = ((1 - p) / p) ** 0.5

    def forward(self, x):
        if not self.training or self.sigma == 0:
            return x
        return x * (1 + self.sigma * torch.randn_like(x))


def dropout(p, gaussian=False):
    # p is the retention prob (paper convention)
    return GaussianDropout(p) if gaussian else nn.Dropout(1 - p)


class MLP(nn.Module):
    # p_in, p_hidden are retention probs like in the paper (1.0 = no dropout)
    def __init__(self, sizes, p_in=1.0, p_hidden=1.0, gaussian=False):
        super().__init__()
        layers = [dropout(p_in, gaussian)]
        for i in range(len(sizes) - 2):
            layers += [nn.Linear(sizes[i], sizes[i + 1]), nn.ReLU(), dropout(p_hidden, gaussian)]
        layers.append(nn.Linear(sizes[-2], sizes[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ConvNet(nn.Module):
    # CIFAR-10 net from Table 4: conv 96-128-256 (5x5), each ReLU + maxpool 3x3/2, FC 2048-2048-10.
    # p: 6 retention probs for input, conv1, conv2, conv3, fc1, fc2 outputs (paper: .9 .75 .75 .5 .5 .5).
    # ceil_mode pooling gives 32 -> 16 -> 8 -> 4 like cuda-convnet, so fc1 gets 256*4*4 inputs.
    def __init__(self, p=(1.0,) * 6, channels=(96, 128, 256), fc=(2048, 2048), n_classes=10,
                 gaussian=False):
        super().__init__()
        assert len(p) == 6
        layers = [dropout(p[0], gaussian)]
        c_in = 3
        for c, pk in zip(channels, p[1:4]):
            layers += [nn.Conv2d(c_in, c, 5, padding=2), nn.ReLU(),
                       nn.MaxPool2d(3, 2, ceil_mode=True), dropout(pk, gaussian)]
            c_in = c
        layers.append(nn.Flatten())
        d_in = c_in * 4 * 4
        for d, pk in zip(fc, p[4:6]):
            layers += [nn.Linear(d_in, d), nn.ReLU(), dropout(pk, gaussian)]
            d_in = d
        layers.append(nn.Linear(d_in, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def max_norm_(model, c):
    # clip incoming weight vector of each hidden unit (or each conv filter) to norm <= c.
    # the output layer (last one) is not constrained
    layers = [m for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
    for m in layers[:-1]:
        w = m.weight.view(m.weight.shape[0], -1)
        norms = w.norm(dim=1, keepdim=True)
        w.mul_(norms.clamp(max=c) / norms.clamp(min=1e-8))


if __name__ == "__main__":
    model = MLP([784, 1024, 1024, 2048, 10], p_in=0.8, p_hidden=0.5)
    print(model)
    print("params:", sum(p.numel() for p in model.parameters()))

    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.Linear):
                m.weight.mul_(10)
    max_norm_(model, 2.0)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            print(round(m.weight.norm(dim=1).max().item(), 3))

    net = ConvNet(p=(0.9, 0.75, 0.75, 0.5, 0.5, 0.5))
    print(net)
    print("params:", sum(p.numel() for p in net.parameters()))
    print("out:", tuple(net(torch.randn(2, 3, 32, 32)).shape))
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                m.weight.mul_(100)
    max_norm_(net, 4.0)
    for m in net.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            print(type(m).__name__, round(m.weight.flatten(1).norm(dim=1).max().item(), 3))