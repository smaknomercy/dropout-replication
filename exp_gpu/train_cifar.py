# Table 4: CIFAR-10 conv net without dropout / dropout in FC layers / dropout everywhere.
import argparse
import csv
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from common.data import load_cifar10, batches
from common.models import ConvNet, max_norm_
from common.train import get_device, evaluate

# retention probs for input, conv1, conv2, conv3, fc1, fc2
VARIANTS = {
    "none": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    "fc": (1.0, 1.0, 1.0, 1.0, 0.5, 0.5),
    "all": (0.9, 0.75, 0.75, 0.5, 0.5, 0.5),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, default="all")
    ap.add_argument("--p", type=float, nargs=6, default=None, help="override the variant's probs")
    ap.add_argument("--gaussian", action="store_true", help="N(1, (1-p)/p) noise instead of Bernoulli")
    ap.add_argument("--max-norm", type=float, default=4.0, help="0 = off")
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--lr-decay", type=float, default=1.0)
    ap.add_argument("--momentum", type=float, default=0.95)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--zca-eps", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default="results/cifar")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1)
    args = ap.parse_args()
    args.p = args.p or list(VARIANTS[args.variant])

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = get_device(args.device)
    name = args.name or f"{args.variant}_lr{args.lr:g}_s{args.seed}"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, name + ".json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    d = load_cifar10(zca_eps=args.zca_eps)
    X, y = [t.to(device) for t in d["train"]]
    X_val, y_val = [t.to(device) for t in d["val"]]
    X_test, y_test = [t.to(device) for t in d["test"]]

    model = ConvNet(p=args.p, gaussian=args.gaussian).to(device)
    weights = [p for n, p in model.named_parameters() if n.endswith("weight")]
    biases = [p for n, p in model.named_parameters() if n.endswith("bias")]
    opt = torch.optim.SGD(
        [{"params": weights, "weight_decay": args.l2},
         {"params": biases, "weight_decay": 0.0}],
        lr=args.lr, momentum=args.momentum)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, args.lr_decay)
    g = torch.Generator().manual_seed(args.seed)

    log = open(os.path.join(args.out, name + ".csv"), "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["epoch", "train_loss", "train_err", "val_err", "test_err", "time"])

    print(f"{name}: p={args.p} lr={args.lr} max_norm={args.max_norm} device={device}")
    start = time.time()
    t_last, last_epoch = start, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in batches(X, y, args.batch_size, generator=g):
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if args.max_norm:
                max_norm_(model, args.max_norm)
        sched.step()
        if epoch % args.eval_every and epoch != args.epochs:
            continue

        train_err, train_loss = evaluate(model, X, y, batch_size=500)
        val_err, _ = evaluate(model, X_val, y_val, batch_size=500)
        test_err, _ = evaluate(model, X_test, y_test, batch_size=500)
        dt = (time.time() - t_last) / (epoch - last_epoch)
        t_last, last_epoch = time.time(), epoch
        writer.writerow([epoch, round(train_loss, 5), train_err, val_err, test_err, round(dt, 1)])
        log.flush()
        eta = (time.time() - start) / epoch * (args.epochs - epoch)
        print(f"{epoch:4d}  loss {train_loss:.4f}  train {train_err:.2f}  "
              f"val {val_err:.2f}  test {test_err:.2f}  {dt:.0f}s  eta {eta / 60:.0f}m", flush=True)
        if not math.isfinite(train_loss):
            print("diverged, stopping")
            break

    log.close()
    if args.save:
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(model.state_dict(), f"checkpoints/{name}.pt")


if __name__ == "__main__":
    main()
