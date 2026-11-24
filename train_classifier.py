"""Supervised training on the 5,000 labeled STL-10 images, evaluated on the 8,000 test images.

Experiments (same ResNet-18 architecture and schedule in all of them):
    python train_classifier.py --init scratch                              # baseline
    python train_classifier.py --init imagenet                             # ImageNet fine-tune
    python train_classifier.py --init checkpoints/simclr_backbone.pt       # SimCLR fine-tune
    add  --protocol linear  to freeze the backbone and train only the linear head (linear probe)
    add  --label_frac 0.1   to use only 10% of the labels (label-efficiency study)
"""
import argparse
import os
import time

import torch
import torch.nn as nn

from common import (CLASSES, Classifier, build_backbone, compute_metrics, iterate_batches, load_stl10,
                    predict, save_json, set_seed, subsample_per_class, supervised_augment, to_gpu_float)

ROOT = os.path.dirname(os.path.abspath(__file__))


def init_name(init):
    return init if init in ("scratch", "imagenet") else "simclr"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="scratch", help="scratch | imagenet | path/to/simclr_backbone.pt")
    ap.add_argument("--protocol", default="finetune", choices=["finetune", "linear"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None, help="head LR (default depends on setting)")
    ap.add_argument("--backbone_lr_mult", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=5e-4)
    ap.add_argument("--label_frac", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    # sensible defaults: from scratch -> one LR for everything;
    # pretrained -> smaller LR for the backbone so the pretrained features are not destroyed.
    if args.protocol == "linear":
        args.lr = args.lr or 0.1
        args.backbone_lr_mult = 0.0
        args.weight_decay = 0.0
    elif args.init == "scratch":
        args.lr = args.lr or 0.05
        args.backbone_lr_mult = 1.0 if args.backbone_lr_mult is None else args.backbone_lr_mult
    else:
        args.lr = args.lr or 0.05
        args.backbone_lr_mult = 0.1 if args.backbone_lr_mult is None else args.backbone_lr_mult
    name = args.name or f"{init_name(args.init)}_{args.protocol}_frac{args.label_frac:g}_seed{args.seed}"

    set_seed(args.seed)
    device = "cuda"
    torch.backends.cudnn.benchmark = True

    x_tr, y_tr = load_stl10("train")
    x_te, y_te = load_stl10("test")
    x_tr, y_tr = subsample_per_class(x_tr, y_tr, args.label_frac, args.seed)
    print(f"[{name}] train {len(x_tr)} / test {len(x_te)}", flush=True)

    model = Classifier(build_backbone(args.init)).to(device).to(memory_format=torch.channels_last)
    if args.protocol == "linear":
        for p in model.backbone.parameters():
            p.requires_grad = False
        params = [{"params": model.head.parameters(), "lr": args.lr}]
    else:
        params = [{"params": model.backbone.parameters(), "lr": args.lr * args.backbone_lr_mult},
                  {"params": model.head.parameters(), "lr": args.lr}]
    opt = torch.optim.SGD(params, momentum=0.9, nesterov=True, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(x_tr) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    crit = nn.CrossEntropyLoss()

    history, t_start = [], time.time()
    for epoch in range(args.epochs):
        model.train()
        if args.protocol == "linear":
            model.backbone.eval()  # keep frozen BatchNorm statistics
        loss_sum, correct, seen = 0.0, 0, 0
        for idx in iterate_batches(len(x_tr), args.batch_size, shuffle=True, drop_last=True):
            xb = supervised_augment(to_gpu_float(x_tr[idx], device)).contiguous(memory_format=torch.channels_last)
            yb = y_tr[idx].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb)
            loss = crit(out.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            correct += (out.argmax(1) == yb).sum().item()
            seen += len(idx)
        rec = {"epoch": epoch + 1, "train_loss": loss_sum / seen, "train_acc": correct / seen}
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            # test accuracy is only logged for the learning curves; the reported number is
            # always the LAST epoch (no model selection on the test set).
            rec["test_acc"] = (predict(model, x_te, device) == y_te).float().mean().item()
            print(f"[{name}] ep {epoch + 1} loss {rec['train_loss']:.3f} train {rec['train_acc'] * 100:.1f}% "
                  f"test {rec['test_acc'] * 100:.2f}%", flush=True)
        history.append(rec)

    metrics = compute_metrics(y_te.numpy(), predict(model, x_te, device).numpy())
    out = {"name": name, "args": vars(args), "init": init_name(args.init), "metrics": metrics,
           "history": history, "train_time_s": time.time() - t_start, "classes": CLASSES}
    save_json(out, os.path.join(ROOT, "results", f"{name}.json"))
    print(f"[{name}] FINAL acc {metrics['accuracy'] * 100:.2f}%  macro-F1 {metrics['macro_f1'] * 100:.2f}%  "
          f"({out['train_time_s'] / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
