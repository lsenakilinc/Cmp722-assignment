"""SimCLR self-supervised pretraining of ResNet-18 on the STL-10 unlabeled split (100k images).

Usage:
    python pretrain_simclr.py --epochs 100            # full run (resumes automatically)
    python pretrain_simclr.py --epochs 1 --max_steps 50 --tag timing   # quick timing test
"""
import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (build_backbone, iterate_batches, knn_accuracy, load_stl10, save_json,
                    set_seed, simclr_augment, to_gpu_float)

ROOT = os.path.dirname(os.path.abspath(__file__))


class SimCLR(nn.Module):
    def __init__(self, proj_dim=128):
        super().__init__()
        self.backbone = build_backbone("scratch")
        self.projector = nn.Sequential(
            nn.Linear(512, 512, bias=False), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Linear(512, proj_dim),
        )

    def forward(self, x):
        return self.projector(self.backbone(x))


def nt_xent(z1, z2, temperature):
    """Normalized temperature-scaled cross entropy (SimCLR loss) over 2N views."""
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    n = z1.shape[0]
    sim = z @ z.T / temperature
    sim.fill_diagonal_(float("-inf"))  # remove self-similarity
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, targets)


def lr_at(step, total, warmup, base_lr):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--knn_every", type=int, default=10)
    ap.add_argument("--max_steps", type=int, default=0, help="stop early (timing tests)")
    ap.add_argument("--tag", default="simclr")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    ckpt_dir = os.path.join(ROOT, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    last_path = os.path.join(ckpt_dir, f"{args.tag}_last.pt")

    print("Loading STL-10 ...", flush=True)
    x_unl, _ = load_stl10("unlabeled")
    x_tr, y_tr = load_stl10("train")
    x_te, y_te = load_stl10("test")
    # SSL uses ONLY images (no labels): unlabeled split + train images.
    x_ssl = torch.cat([x_unl, x_tr])
    del x_unl
    print(f"SSL images: {len(x_ssl)}", flush=True)

    model = SimCLR().to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    steps_per_epoch = len(x_ssl) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup = steps_per_epoch * args.warmup_epochs

    start_epoch, history = 0, []
    if os.path.exists(last_path) and args.max_steps == 0:
        st = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start_epoch, history = st["epoch"], st["history"]
        print(f"Resumed from epoch {start_epoch}", flush=True)

    step = start_epoch * steps_per_epoch
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for idx in iterate_batches(len(x_ssl), args.batch_size, shuffle=True, drop_last=True):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, warmup, args.lr)
            x = to_gpu_float(x_ssl[idx], device)
            v1 = simclr_augment(x).contiguous(memory_format=torch.channels_last)
            v2 = simclr_augment(x).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(torch.cat([v1, v2]))
            z1, z2 = z.chunk(2)
            loss = nt_xent(z1, z2, args.temperature)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item()
            n += 1
            step += 1
            if n % 50 == 0:
                print(f"  ep {epoch + 1} it {n}/{steps_per_epoch} loss {loss_sum / n:.4f} "
                      f"{(time.time() - t0) / n:.3f}s/it", flush=True)
            if args.max_steps and n >= args.max_steps:
                break

        ep_time = time.time() - t0
        rec = {"epoch": epoch + 1, "loss": loss_sum / n, "time_s": ep_time, "lr": opt.param_groups[0]["lr"]}
        if args.max_steps:
            per_it = ep_time / n
            print(f"TIMING: {per_it:.3f}s/it -> {per_it * steps_per_epoch / 60:.1f} min/epoch, "
                  f"peak GPU mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
            return
        if (epoch + 1) % args.knn_every == 0 or epoch + 1 == args.epochs or epoch == 0:
            rec["knn_acc"] = knn_accuracy(model.backbone, x_tr, y_tr, x_te, y_te, device)
        history.append(rec)
        print(f"Epoch {epoch + 1}/{args.epochs} loss {rec['loss']:.4f} time {ep_time:.0f}s"
              + (f" kNN {rec['knn_acc'] * 100:.2f}%" if "knn_acc" in rec else ""), flush=True)

        state = {"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1,
                 "history": history, "args": vars(args)}
        torch.save(state, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)

    # final backbone-only checkpoint used by train_classifier.py
    torch.save({"backbone": model.backbone.state_dict(), "epoch": args.epochs, "args": vars(args)},
               os.path.join(ckpt_dir, f"{args.tag}_backbone.pt"))
    save_json({"args": vars(args), "history": history}, os.path.join(ROOT, "results", f"{args.tag}_pretrain.json"))
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
