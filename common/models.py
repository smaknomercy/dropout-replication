import torch
import torch.nn as nn


class MLP(nn.Module):
    # p_in, p_hidden are retention probs like in the paper (1.0 = no dropout)
    def __init__(self, sizes, p_in=1.0, p_hidden=1.0):
        super().__init__()
        layers = [nn.Dropout(1 - p_in)]
        for i in range(len(sizes) - 2):
            layers += [nn.Linear(sizes[i], sizes[i + 1]), nn.ReLU(), nn.Dropout(1 - p_hidden)]
        layers.append(nn.Linear(sizes[-2], sizes[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def max_norm_(model, c):
    # clip incoming weight vector of each hidden unit to norm <= c
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    for m in linears[:-1]:
        norms = m.weight.norm(dim=1, keepdim=True)
        m.weight.mul_(norms.clamp(max=c) / norms.clamp(min=1e-8))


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