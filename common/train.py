import argparse
import csv
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from common.data import load_mnist, batches
from common.models import MLP, max_norm_


def get_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, X, y, batch_size=1000):
    model.eval()
    wrong, loss = 0, 0.0
    for xb, yb in batches(X, y, batch_size, shuffle=False):
        out = model(xb)
        loss += F.cross_entropy(out, yb, reduction="sum").item()
        wrong += (out.argmax(1) != yb).sum().item()
    return 100 * wrong / len(X), loss / len(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[784, 1024, 1024, 2048, 10])
    ap.add_argument("--dropout-in", type=float, default=1.0)
    ap.add_argument("--dropout-hidden", type=float, default=1.0)
    ap.add_argument("--gaussian", action="store_true", help="N(1, (1-p)/p) noise instead of Bernoulli")
    ap.add_argument("--max-norm", type=float, default=None)
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--lr-decay", type=float, default=1.0)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--ckpt", default=None, help="checkpoint file, resume from it if it exists")
    ap.add_argument("--ckpt-every", type=int, default=50)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = get_device(args.device)
    name = args.name or f"mlp_s{args.seed}"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, name + ".json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    d = load_mnist(n_train=args.n_train, seed=args.seed)
    X, y = [t.to(device) for t in d["train"]]
    X_val, y_val = [t.to(device) for t in d["val"]]
    X_test, y_test = [t.to(device) for t in d["test"]]

    model = MLP(args.sizes, args.dropout_in, args.dropout_hidden, args.gaussian).to(device)
    weights = [p for n, p in model.named_parameters() if n.endswith("weight")]
    biases = [p for n, p in model.named_parameters() if n.endswith("bias")]
    opt = torch.optim.SGD(
        [{"params": weights, "weight_decay": args.l2},
         {"params": biases, "weight_decay": 0.0}],
        lr=args.lr, momentum=args.momentum)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, args.lr_decay)
    g = torch.Generator().manual_seed(args.seed)

    start_epoch = 1
    if args.ckpt and os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        g.set_state(ck["gen"])
        torch.set_rng_state(ck["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"])
        start_epoch = ck["epoch"] + 1
        print(f"resumed from epoch {ck['epoch']}", flush=True)

    # on resume keep the csv rows up to the checkpoint, the rest is redone
    csv_path = os.path.join(args.out, name + ".csv")
    rows = []
    if start_epoch > 1 and os.path.exists(csv_path):
        with open(csv_path) as f:
            rows = [r for r in list(csv.reader(f))[1:] if int(r[0]) < start_epoch]
    log = open(csv_path, "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["epoch", "train_loss", "train_err", "val_err", "test_err", "time"])
    writer.writerows(rows)
    log.flush()

    start = time.time()
    t_last, last_epoch = start, start_epoch - 1
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        for xb, yb in batches(X, y, args.batch_size, generator=g):
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if args.max_norm:
                max_norm_(model, args.max_norm)
        sched.step()
        if args.ckpt and (epoch % args.ckpt_every == 0 or epoch == args.epochs):
            ck = {"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
                  "sched": sched.state_dict(), "gen": g.get_state(), "rng": torch.get_rng_state()}
            if device.type == "cuda":
                ck["cuda_rng"] = torch.cuda.get_rng_state()
            torch.save(ck, args.ckpt + ".tmp")
            os.replace(args.ckpt + ".tmp", args.ckpt)
        if epoch % args.eval_every and epoch != args.epochs:
            continue

        train_err, train_loss = evaluate(model, X, y)
        val_err, _ = evaluate(model, X_val, y_val)
        test_err, _ = evaluate(model, X_test, y_test)
        dt = (time.time() - t_last) / (epoch - last_epoch)
        t_last, last_epoch = time.time(), epoch
        writer.writerow([epoch, round(train_loss, 5), train_err, val_err, test_err, round(dt, 1)])
        log.flush()
        eta = (time.time() - start) / (epoch - start_epoch + 1) * (args.epochs - epoch)
        print(f"{epoch:4d}  loss {train_loss:.4f}  train {train_err:.2f}  "
              f"val {val_err:.2f}  test {test_err:.2f}  {dt:.0f}s  eta {eta / 60:.0f}m", flush=True)
        if not math.isfinite(train_loss):
            print("diverged, stopping", flush=True)
            break

    log.close()
    if args.save:
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(model.state_dict(), f"checkpoints/{name}.pt")


if __name__ == "__main__":
    main()